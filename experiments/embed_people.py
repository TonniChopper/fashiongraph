"""
Embed the people datasets with the project's frozen FashionSigLIP (run on the M4; resumable).

    python experiments/embed_people.py fashionpedia   # 46,781 images -> data/embeddings/fashionpedia_fashionsiglip.npz
    python experiments/embed_people.py fashion144k    # 48,054 images -> data/embeddings/fashion144k_fashionsiglip.npz
    python experiments/embed_people.py texts          # styling-technique prompts -> data/embeddings/styling_text_fashionsiglip.npz
    python experiments/embed_people.py all
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
CACHE = Path("data/processed/embed_cache")
EMB = Path("data/embeddings")
_emb = None
GENDER_PROMPTS = ["a photo of a man wearing an outfit", "a photo of a woman wearing an outfit"]


def embedder():
    global _emb
    if _emb is None:
        from fg.vision.embedder import FashionEmbedder
        _emb = FashionEmbedder()
    return _emb


def encode(images, batch):
    return np.asarray(embedder().encode_images(images, batch_size=batch), np.float32)


def fashionpedia(a):
    import pyarrow.parquet as pq
    from PIL import Image
    CACHE.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob("data/raw/fashionpedia/data/*.parquet"))
    for f in files:
        c = CACHE / ("fp_" + Path(f).stem + ".npz")
        if c.exists():
            print("cached", c.name); continue
        t = pq.read_table(f, columns=["image_id", "image"])
        ids, imgs = t.column("image_id").to_pylist(), t.column("image").to_pylist()
        vecs = []
        for s in range(0, len(ids), a.batch):
            vecs.append(encode([Image.open(io.BytesIO(x["bytes"])).convert("RGB") for x in imgs[s:s + a.batch]], a.batch))
            if (s // a.batch) % 20 == 0:
                print(f"{Path(f).name}: {s + a.batch}/{len(ids)}", flush=True)
        np.savez(c, ids=np.array(ids), E=np.concatenate(vecs),
                 split=np.array(["val" if "val-" in f else "train"] * len(ids)))
    parts = [np.load(CACHE / ("fp_" + Path(f).stem + ".npz")) for f in files]
    np.savez_compressed(EMB / "fashionpedia_fashionsiglip.npz", ids=np.concatenate([p["ids"] for p in parts]),
                        embeddings=np.concatenate([p["E"] for p in parts]),
                        split=np.concatenate([p["split"] for p in parts]))
    print("wrote", EMB / "fashionpedia_fashionsiglip.npz")


def fashion144k(a):
    from PIL import Image
    m = np.load("data/processed/fashion144k_meta.npz", allow_pickle=True)
    root = "data/raw/fashion144k/Fashion144k_v1/photos/"
    names = sorted({str(n) for n, h in zip(m["names"], m["have"]) if h})
    CACHE.mkdir(parents=True, exist_ok=True)
    chunk = 4096
    for c0 in range(0, len(names), chunk):
        c = CACHE / f"f144_{c0:06d}.npz"
        if c.exists():
            continue
        part = names[c0:c0 + chunk]
        vecs = [encode([Image.open(root + n).convert("RGB") for n in part[s:s + a.batch]], a.batch)
                for s in range(0, len(part), a.batch)]
        np.savez(c, names=np.array(part), E=np.concatenate(vecs))
        print(f"fashion144k: {c0 + len(part)}/{len(names)}", flush=True)
    parts = [np.load(CACHE / f"f144_{c0:06d}.npz") for c0 in range(0, len(names), chunk)]
    np.savez_compressed(EMB / "fashion144k_fashionsiglip.npz", names=np.concatenate([p["names"] for p in parts]),
                        embeddings=np.concatenate([p["E"] for p in parts]))
    print("wrote", EMB / "fashion144k_fashionsiglip.npz")


def richwear(a):
    """RichWear street photos (whatever part of the archive was downloaded)."""
    from PIL import Image
    root = "data/raw/richwear/RichWear/photos/"
    names = sorted(os.path.relpath(f, root) for f in glob.glob(root + "*/*.jpg"))
    CACHE.mkdir(parents=True, exist_ok=True)
    chunk, parts = 2048, []
    for c0 in range(0, len(names), chunk):
        part = names[c0:c0 + chunk]
        c = CACHE / f"rw_{c0:06d}_{len(part)}.npz"
        if not (c.exists() and list(np.load(c)["names"]) == part):
            vecs = [encode([Image.open(root + n).convert("RGB") for n in part[s:s + a.batch]], a.batch)
                    for s in range(0, len(part), a.batch)]
            np.savez(c, names=np.array(part), E=np.concatenate(vecs))
            print(f"richwear: {c0 + len(part)}/{len(names)}", flush=True)
        parts.append(np.load(c))
    T = np.asarray(embedder().encode_texts(GENDER_PROMPTS), np.float32)
    np.savez_compressed(EMB / "richwear_fashionsiglip.npz", names=np.concatenate([p["names"] for p in parts]),
                        embeddings=np.concatenate([p["E"] for p in parts]), gender_text=T)
    print("wrote", EMB / "richwear_fashionsiglip.npz")


def texts(a):
    from fg.vision.styling import load_vocab, prompts
    vocab = load_vocab()
    T = np.asarray(embedder().encode_texts(prompts(vocab)), np.float32)
    np.savez_compressed(EMB / "styling_text_fashionsiglip.npz", keys=np.array([v["key"] for v in vocab]), embeddings=T)
    print("wrote", EMB / "styling_text_fashionsiglip.npz")


def visuelle(a):
    """Visuelle 2.0 product images (data/raw/visuelle/images/<season>/<id>.png), names like 'PE17/00005.png'."""
    from PIL import Image
    names = sorted(str(Path(f).relative_to("data/raw/visuelle/images")) for f in glob.glob("data/raw/visuelle/images/*/*.png"))
    vecs, kept, bad = [], [], []
    for s in range(0, len(names), a.batch):
        imgs, ok = [], []
        for n in names[s:s + a.batch]:
            try:
                imgs.append(Image.open(Path("data/raw/visuelle/images") / n).convert("RGB")); ok.append(n)
            except OSError:
                bad.append(n)                                   # a few files in the archive are corrupt
        if imgs:
            vecs.append(encode(imgs, a.batch)); kept += ok
        if (s // a.batch) % 10 == 0:
            print(f"visuelle: {s + a.batch}/{len(names)}", flush=True)
    np.savez_compressed(EMB / "visuelle_fashionsiglip.npz", names=np.array(kept), embeddings=np.concatenate(vecs))
    print("wrote", EMB / "visuelle_fashionsiglip.npz", len(kept), "images; skipped", len(bad), bad[:5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fashionpedia", "fashion144k", "richwear", "visuelle", "texts", "all"])
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    for w in (["texts", "fashionpedia", "fashion144k"] if a.what == "all" else [a.what]):
        {"fashionpedia": fashionpedia, "fashion144k": fashion144k, "richwear": richwear, "visuelle": visuelle, "texts": texts}[w](a)


if __name__ == "__main__":
    main()
