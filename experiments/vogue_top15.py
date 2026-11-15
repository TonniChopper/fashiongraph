"""
Vogue Runway top-15 (tonyassi/vogue-runway-top15-512px): 87,547 looks, 15 houses, 1,679 shows,
1996–2023. Download, then embed with the project's frozen FashionSigLIP.

    python experiments/vogue_top15.py download     # 5 parquet files, ~2.0 GB -> data/raw/vogue_top15/
    python experiments/vogue_top15.py embed        # -> data/embeddings/vogue_top15_fashionsiglip.npz
    python experiments/vogue_top15.py stats        # counts per house / decade / show type

`embed` works one parquet file at a time and keeps a per-file cache in data/processed/vogue_top15/,
so it can be stopped and resumed. Run it on the M4 (needs torch + the project venv).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

REPO = "tonyassi/vogue-runway-top15-512px"
RAW = Path("data/raw/vogue_top15")
CACHE = Path("data/processed/vogue_top15")
OUT = Path("data/embeddings/vogue_top15_fashionsiglip.npz")


def download(a):
    from huggingface_hub import hf_hub_download, list_repo_files
    files = sorted(f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))
    for f in files:
        p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW)
        print(f"{f}: {os.path.getsize(p) / 1e6:.0f} MB")
    readme = hf_hub_download(REPO, "README.md", repo_type="dataset", local_dir=RAW)
    print("label names in", readme)


def label_names():
    """Class names from the dataset card: 'house,season year type'."""
    txt = (RAW / "README.md").read_text()
    return {int(k): v for k, v in re.findall(r"'(\d+)': (.+)", txt)}


def parse(label: str) -> dict:
    house, show = label.split(",", 1)
    year = re.search(r"(19|20)\d\d", show)
    kind = ("couture" if "couture" in show else "menswear" if "menswear" in show else
            "resort" if "resort" in show else "pre-fall" if "pre fall" in show else
            "ready-to-wear" if "ready to wear" in show else "other")
    season = "spring" if "spring" in show else "fall" if "fall" in show else ""
    return dict(house=house.strip(), show=show.strip(), year=int(year.group()) if year else -1,
                type=kind, season=season)


def embed(a):
    import pyarrow.parquet as pq  # noqa: F401  (needed only for files not yet cached)
    from PIL import Image
    names = label_names()
    emb = None
    CACHE.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.rglob("*.parquet"))
    for f in files:
        cache = CACHE / (f.stem + ".npz")
        if cache.exists():
            print("cached", f.name)
            continue
        if emb is None:
            from fg.vision.embedder import FashionEmbedder
            emb = FashionEmbedder()
        t = pq.read_table(f)
        imgs, labels = t.column("image").to_pylist(), t.column("label").to_pylist()
        vecs = []
        for s in range(0, len(imgs), a.batch):
            batch = [Image.open(io.BytesIO(x["bytes"])).convert("RGB") for x in imgs[s:s + a.batch]]
            vecs.append(np.asarray(emb.encode_images(batch, batch_size=a.batch), np.float32))
            if (s // a.batch) % 20 == 0:
                print(f"{f.name}: {s + len(batch)}/{len(imgs)}", flush=True)
        np.savez_compressed(cache, embeddings=np.concatenate(vecs), labels=np.array(labels),
                            row=np.arange(len(labels)))
    parts = [np.load(CACHE / (f.stem + ".npz")) for f in files]
    E = np.concatenate([p["embeddings"] for p in parts])
    lab = np.concatenate([p["labels"] for p in parts])
    src = np.concatenate([[f.name] * len(p["labels"]) for f, p in zip(files, parts)])
    row = np.concatenate([p["row"] for p in parts])
    meta = [dict(parse(names[int(l)]), label=int(l)) for l in lab]
    np.savez_compressed(OUT, embeddings=E, metadata=json.dumps(meta), parquet_file=src, row=row)
    print(f"wrote {OUT}: {E.shape}")


def stats(a):
    d = np.load(OUT, allow_pickle=True)
    meta = json.loads(str(d["metadata"]))
    print(len(meta), "looks,", len({m["label"] for m in meta}), "shows")
    print("houses:", Counter(m["house"] for m in meta).most_common())
    print("decades:", sorted(Counter(m["year"] // 10 * 10 for m in meta).items()))
    print("types:", Counter(m["type"] for m in meta).most_common())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "embed", "stats"])
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    {"download": download, "embed": embed, "stats": stats}[a.cmd](a)


if __name__ == "__main__":
    main()
