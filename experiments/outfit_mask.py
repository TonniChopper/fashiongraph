"""
Outfit-only embeddings: cut the clothes out of a photo, drop background and body, embed what is left.

Human parsing with SegFormer (mattmdjaga/segformer_b2_clothes, 18 classes) gives three images per photo,
each embedded with the project's frozen FashionSigLIP:

  full    the photo as it is
  person  the whole person (clothes, face, hair, skin) on neutral grey, cropped to the person: background removed,
          body kept
  outfit  garment pixels only (clothes, shoes, bag, hat, belt, scarf, sunglasses) on neutral grey, cropped to
          the outfit and padded to a square; face, hair, arms, legs and the background are removed
  scene   the photo with the whole person (garments and skin) painted grey: background only

The scene variant is the control. If the source of a photo (runway / RichWear / Chictopia) can be told from the
background alone, a model trained on source labels can learn the background. The person variant removes the background
but keeps the body; the outfit variant also removes the body and shows how much of the source is still
visible in the clothes themselves.

    python experiments/outfit_mask.py segment --source surrey              # all 1,064 images
    python experiments/outfit_mask.py segment --source vogue --n 2000      # Vogue archive, 87,547 looks
    python experiments/outfit_mask.py segment --source richwear --n 2000
    python experiments/outfit_mask.py segment --source chictopia --n 2000
    python experiments/outfit_mask.py segment --source runway              # optional: the 2,221 pilot looks

Full photos are not encoded again: their embeddings are taken from the existing files. --variants person outfit
skips the scene control. Photos are shrunk to 768 px first; the encoder sees 224 px anyway.
    python experiments/outfit_mask.py examples --source runway --k 12      # side-by-side panels to look at
    python experiments/outfit_mask.py probe                                # numpy only

segment and examples need torch, transformers and open_clip (run them on the laptop, MPS is used if present).
probe needs numpy only. Output: data/embeddings/masked_<source>_fashionsiglip.npz,
experiments/out/mask_examples/, experiments/out/outfit_mask_results.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")

SEG_MODEL = "mattmdjaga/segformer_b2_clothes"
LABELS = ["Background", "Hat", "Hair", "Sunglasses", "Upper-clothes", "Skirt", "Pants", "Dress", "Belt",
          "Left-shoe", "Right-shoe", "Face", "Left-leg", "Right-leg", "Left-arm", "Right-arm", "Bag", "Scarf"]
GARMENT = [1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17]          # everything worn; no hair, face or skin
PERSON = list(range(1, 18))                              # garments + hair + face + skin
GREY = (128, 128, 128)
EMB = Path("data/embeddings")
OUT_JSON = "experiments/out/outfit_mask_results.json"
SURREY = "data/raw/surrey-aesthetics"


# ------------------------------------------------------------------ image lists
def image_list(source, n, seed=0):
    """(names, paths) for a source. names match the existing embedding files where there is one."""
    if source == "surrey":
        d = os.path.join(SURREY, "images")
        names = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        paths = [os.path.join(d, f) for f in names]
    elif source == "runway":
        import runway_pairs
        looks, _ = runway_pairs.load_looks()
        paths = [l["path"] for l in looks]; names = [os.path.relpath(p, "data/raw/vogue_runway") for p in paths]
    elif source == "vogue":
        import pyarrow.parquet as pq
        files = sorted(Path("data/raw/vogue_top15").rglob("*.parquet"))
        names = [f"{f.name}:{r}" for f in files for r in range(pq.ParquetFile(f).metadata.num_rows)]
        paths = names                                     # images live inside the parquet files
    elif source == "richwear":
        root = "data/raw/richwear/RichWear/photos/"
        names = sorted(os.path.relpath(f, root) for f in glob.glob(root + "*/*.jpg"))
        paths = [root + n_ for n_ in names]
    elif source == "chictopia":
        m = np.load("data/processed/fashion144k_meta.npz", allow_pickle=True)
        root = "data/raw/fashion144k/Fashion144k_v1/photos/"
        names = sorted({str(x) for x, h in zip(m["names"], m["have"]) if h})
        paths = [root + n_ for n_ in names]
    else:
        raise SystemExit(f"unknown source {source}")
    if n and n < len(names):
        ix = np.sort(np.random.default_rng(seed).choice(len(names), n, replace=False))
        names = [names[i] for i in ix]; paths = [paths[i] for i in ix]
    return names, paths


MAX_SIDE = 768        # FashionSigLIP sees 224 px and SegFormer 512 px, so larger photos only cost time


def shrink(img):
    if max(img.size) > MAX_SIDE:
        img = img.copy(); img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def iter_images(source, names, paths, batch):
    """Yields (names, PIL images, at most MAX_SIDE px) in batches, skipping unreadable files."""
    for nm, imgs in _iter_raw(source, names, paths, batch):
        yield nm, [shrink(im) for im in imgs]


def _iter_raw(source, names, paths, batch):
    import io
    from PIL import Image
    if source == "vogue":                                 # read the sampled rows one parquet file at a time
        import pyarrow.parquet as pq
        by_file = {}
        for nm in names:
            f, r = nm.rsplit(":", 1); by_file.setdefault(f, []).append(int(r))
        for f, rows in by_file.items():
            col = pq.read_table(next(Path("data/raw/vogue_top15").rglob(f)), columns=["image"]).column("image")
            for s in range(0, len(rows), batch):
                part = rows[s:s + batch]
                yield ([f"{f}:{r}" for r in part],
                       [Image.open(io.BytesIO(col[r].as_py()["bytes"])).convert("RGB") for r in part])
        return
    for s in range(0, len(paths), batch):
        imgs, nm = [], []
        for n_, p in zip(names[s:s + batch], paths[s:s + batch]):
            try:
                imgs.append(Image.open(p).convert("RGB")); nm.append(n_)
            except OSError:
                continue
        if imgs:
            yield nm, imgs


def full_lookup(source):
    """name -> the existing full-photo embedding, so full photos are not encoded again."""
    if source == "surrey":
        d = np.load(EMB / "surrey_fashionsiglip.npz", allow_pickle=True); keys = [str(x) for x in d["names"]]
    elif source == "runway":                              # same order as runway_pairs.load_looks
        d = np.load(EMB / "runway_fashionsiglip.npz", allow_pickle=True); keys = image_list("runway", 0)[0]
    elif source == "vogue":
        d = np.load(EMB / "vogue_top15_fashionsiglip.npz", allow_pickle=True)
        keys = [f"{f}:{r}" for f, r in zip(d["parquet_file"], d["row"])]
    elif source == "richwear":
        d = np.load(EMB / "richwear_fashionsiglip.npz", allow_pickle=True); keys = [str(x) for x in d["names"]]
    else:
        d = np.load(EMB / "fashion144k_fashionsiglip.npz", allow_pickle=True); keys = [str(x) for x in d["names"]]
    E = d["embeddings"]
    if len(keys) != len(E):
        return {}
    return {k: E[i] for i, k in enumerate(keys)}


# ------------------------------------------------------------------ masks and composites (numpy + PIL only)
def clean_mask(mask, min_share=0.2):
    """Keep connected parts of a binary mask that are at least min_share of the largest part.
    Drops stray pixels and, on runway photos, most of the audience in the background."""
    from scipy import ndimage
    lab, k = ndimage.label(mask)
    if k <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, index=np.arange(1, k + 1))
    keep = np.flatnonzero(sizes >= min_share * sizes.max()) + 1
    return np.isin(lab, keep)


def cutout(a, keep, pad=0.06):
    """Pixels of `keep` on neutral grey, cropped to them and padded to a centred square."""
    from PIL import Image
    out = np.empty_like(a); out[:] = GREY; out[keep] = a[keep]
    if not keep.any():
        return Image.fromarray(out)
    ys, xs = np.nonzero(keep)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) * (1 + 2 * pad))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    canvas = Image.new("RGB", (side, side), GREY)
    canvas.paste(Image.fromarray(out[y0:y1, x0:x1]), (side // 2 - (cx - x0), side // 2 - (cy - y0)))
    return canvas


def composites(img, seg):
    """img: PIL RGB, seg: (H, W) int labels. Returns ({"person", "outfit", "scene"} images, stats)."""
    from PIL import Image
    a = np.asarray(img).copy()
    person = clean_mask(np.isin(seg, PERSON))
    garment = np.isin(seg, GARMENT) & person
    stats = dict(person_frac=float(person.mean()), garment_frac=float(garment.mean()))
    scene = a.copy(); scene[person] = GREY
    return {"person": cutout(a, person), "outfit": cutout(a, garment), "scene": Image.fromarray(scene)}, stats


# ------------------------------------------------------------------ models
class Parser:
    def __init__(self, device=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(SEG_MODEL)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(SEG_MODEL).to(self.device).eval()

    def __call__(self, images):
        torch = self.torch
        x = self.proc(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        with torch.no_grad():
            logits = self.model(pixel_values=x).logits
        segs = []
        for img, lg in zip(images, logits):
            up = torch.nn.functional.interpolate(lg[None], size=img.size[::-1], mode="bilinear", align_corners=False)
            segs.append(up.argmax(1)[0].cpu().numpy())
        return segs


def segment(a):
    from fg.vision.embedder import FashionEmbedder
    names, paths = image_list(a.source, a.n)
    parser, emb = Parser(), FashionEmbedder()
    variants = [v for v in ("person", "outfit", "scene") if v in a.variants]
    vecs = {k: [] for k in variants}; stats = []; ok = []
    for nm, imgs in iter_images(a.source, names, paths, a.batch):
        comps = [composites(im, sg) for im, sg in zip(imgs, parser(imgs))]
        flat = [c[0][v] for v in variants for c in comps]          # one encoder call for all variants
        V = np.asarray(emb.encode_images(flat, batch_size=a.batch * len(variants)), np.float32)
        for i, v in enumerate(variants):
            vecs[v].append(V[i * len(imgs):(i + 1) * len(imgs)])
        stats += [c[1] for c in comps]; ok += nm
        print(f"{a.source}: {len(ok)}/{len(paths)}", flush=True)
    full = full_lookup(a.source)
    missing = [n_ for n_ in ok if n_ not in full]
    if missing:                                                    # encode only what the cache does not have
        print(f"encoding {len(missing)} full photos missing from the existing embedding file")
        for nm, imgs in iter_images(a.source, missing, [paths[names.index(m)] for m in missing], a.batch):
            for n_, v in zip(nm, np.asarray(emb.encode_images(imgs, batch_size=a.batch), np.float32)):
                full[n_] = v
    out = EMB / f"masked_{a.source}_fashionsiglip.npz"
    np.savez_compressed(out, names=np.array(ok), full=np.stack([full[n_] for n_ in ok]).astype(np.float32),
                        **{k: np.concatenate(v) for k, v in vecs.items()},
                        person_frac=np.array([x["person_frac"] for x in stats]),
                        garment_frac=np.array([x["garment_frac"] for x in stats]))
    print("wrote", out)


def examples(a):
    from PIL import Image
    names, paths = image_list(a.source, a.k, seed=1)
    parser = Parser()
    od = Path("experiments/out/mask_examples"); od.mkdir(parents=True, exist_ok=True)
    pairs = [(n_, im) for nm, ims in iter_images(a.source, names, paths, a.k) for n_, im in zip(nm, ims)]
    names, imgs = [x[0] for x in pairs], [x[1] for x in pairs]
    for n_, im, sg in zip(names, imgs, parser(imgs)):
        c, st = composites(im, sg)
        h = 384
        tiles = [x.resize((int(x.width * h / x.height), h)) for x in (im, c["person"], c["outfit"], c["scene"])]
        panel = Image.new("RGB", (sum(t.width for t in tiles) + 20, h), (255, 255, 255)); x = 0
        for t in tiles:
            panel.paste(t, (x, 0)); x += t.width + 10
        stem = Path(n_.replace(":", "_")).stem[:40]
        panel.save(od / f"{a.source}_{stem}_g{st['garment_frac']:.2f}.jpg", quality=90)
    print("wrote", len(imgs), "panels to", od)


# ------------------------------------------------------------------ probe (numpy only)
def ridge_cv(X, y, dim=64, lam=1.0, folds=5, seed=0):
    rng = np.random.default_rng(seed); perm = rng.permutation(len(y)); k = len(np.unique(y)); accs = []
    for f in range(folds):
        te = np.zeros(len(y), bool); te[perm[f::folds]] = True
        mu = X[~te].mean(0); V = np.linalg.svd(X[~te] - mu, full_matrices=False)[2][:dim]
        Z = np.c_[(X - mu) @ V.T, np.ones(len(y))]; T = np.eye(k)[y]
        W = np.linalg.solve(Z[~te].T @ Z[~te] + lam * np.eye(Z.shape[1]), Z[~te].T @ T[~te])
        accs.append(float(((Z[te] @ W).argmax(1) == y[te]).mean()))
    return round(float(np.mean(accs)), 3)


def unit(E):
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def probe(a):
    out = {}
    have = {s: np.load(EMB / f"masked_{s}_fashionsiglip.npz") for s in ("runway", "vogue", "richwear", "chictopia")
            if (EMB / f"masked_{s}_fashionsiglip.npz").exists()}
    for s, d in have.items():
        gf = d["garment_frac"]
        out[f"{s}: images / with garments found / median garment share"] = [int(len(gf)), int((gf > 0.01).sum()),
                                                                           round(float(np.median(gf)), 3)]
    # three tiers: runway (pilot looks + Vogue archive together), RichWear, Chictopia
    groups = {"runway": [s for s in ("runway", "vogue") if s in have], "richwear": [s for s in ("richwear",) if s in have],
              "chictopia": [s for s in ("chictopia",) if s in have]}
    groups = {g: v for g, v in groups.items() if v}
    variants = [v for v in ("full", "person", "outfit", "scene") if all(v in have[s].files for s in have)]
    G = {g: {v: np.vstack([have[s][v][have[s]["garment_frac"] > 0.01] for s in ss]) for v in variants}
         for g, ss in groups.items()}
    if len(G) >= 2:
        n = min(len(G[g]["full"]) for g in G); rng = np.random.default_rng(0)
        pick = {g: rng.choice(len(G[g]["full"]), n, replace=False) for g in G}
        y = np.concatenate([np.full(n, i) for i, g in enumerate(G)])
        res = {}
        for v in variants:
            X = unit(np.vstack([G[g][v][pick[g]].astype(np.float64) for g in G]))
            res[v] = {f"PCA-{d}": ridge_cv(X, y, d) for d in (2, 16, 64)}
        out[f"source from each variant ({', '.join(G)}; chance {1 / len(G):.3f}; n={n} each)"] = res

    p = EMB / "masked_surrey_fashionsiglip.npz"
    if p.exists():
        import taste_core as tc
        Dm = np.load(p); Dsur = tc.load_surrey()
        pos = {str(x): i for i, x in enumerate(Dm["names"])}
        if not all(x in pos for x in Dsur["names"]):
            out["Surrey"] = "skipped: run segment --source surrey without --n (all 1,064 images are needed)"
            os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True); json.dump(out, open(OUT_JSON, "w"), indent=1)
            print(json.dumps(out, indent=1)); return
        ix = np.array([pos[x] for x in Dsur["names"]])
        A, B, Y = Dsur["A"], Dsur["B"], Dsur["Y"]
        res = {}
        for v in [v for v in ("full", "person", "outfit", "scene") if v in Dm.files]:
            F = unit(Dm[v][ix].astype(np.float64)); accs = []
            for seed in range(10):
                te = tc.split_mask(Dsur, seed, by="base")
                Z = tc.prep(F, te, 256)
                tr_m, te_m = ~te[A] & ~te[B], te[A] & te[B]
                w = tc.newton_logistic(Z[A[tr_m]] - Z[B[tr_m]], Y[tr_m])
                accs.append(tc.pair_acc(Z, w, A, B, Y, te_m))
            res[v] = [round(float(np.mean(accs)), 3), round(float(np.std(accs)), 3)]
        out["Surrey taste head on each variant (10 base-photo splits; full embedding in the paper: 0.645)"] = res
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["segment", "examples", "probe"])
    ap.add_argument("--source", choices=["surrey", "runway", "vogue", "richwear", "chictopia"])
    ap.add_argument("--n", type=int, default=0, help="sample this many images (0 = all)")
    ap.add_argument("--k", type=int, default=12, help="examples to save")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--variants", nargs="*", default=["person", "outfit", "scene"],
                    help="which cut-outs to embed; full photos come from the existing embedding files")
    a = ap.parse_args()
    if a.cmd in ("segment", "examples") and not a.source:
        ap.error("--source is required")
    {"segment": segment, "examples": examples, "probe": probe}[a.cmd](a)


if __name__ == "__main__":
    main()
