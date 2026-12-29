"""How much should a cut-out garment count when a photo is shopped?

Fashion144k file names say what is worn ("black-zara-boots"). For each labelled garment we look for
products in its slot and count how many of the first ten have the right colour and kind, with the crop
weighted 0, 0.5, 1 or 2 against the whole-photo query. The weight is chosen on the validation split,
reported on the test split, and stored in ``data/embeddings/shop_crops.json``, where the app reads it.

Needs torch, the segmenter and the photos:  python experiments/shop_crops.py [--posts 600]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from fg.config import settings
from fg.shop.catalog import Catalog
from fg.shop.crops import garment_crops, weight_path
from fg.shop.heads import parse_street_name, unit
from fg.shop.vocab import SLOT_OF

WEIGHTS = (0.0, 0.5, 1.0, 2.0)


def measure(posts: list[str], cat: Catalog, segmenter, embedder, folder) -> dict[float, dict]:
    """Share of the first ten products with the worn colour / kind, per weight, where a crop exists."""
    from PIL import Image
    from tqdm import tqdm

    h = cat.heads
    pool = {}
    for s in set(SLOT_OF.values()):
        idx = np.where((cat.slot == s) & (cat.colour != ""))[0]
        if len(idx) and h.has_slot(s):
            pool[s] = (idx, h.in_slot(cat.vectors[idx], s))
    hits = {w: defaultdict(list) for w in WEIGHTS}
    for name in tqdm(posts):
        try:
            image = Image.open(folder / name).convert("RGB")
        except OSError:
            continue
        look = embedder.encode_images([image])[0]
        crops = garment_crops(image, look, h, segmenter, embedder)
        for kind, colour in parse_street_name(name):
            s = SLOT_OF.get(kind)
            if s not in crops or s not in pool:
                continue
            idx, V = pool[s]
            base, cut = h.translate(look, s, "photo"), h.centre(crops[s], "photo")
            for w in WEIGHTS:
                top = idx[np.argsort(-(V @ unit(base + w * cut)))[:10]]
                hits[w]["colour"].append(float((cat.colour[top] == colour).mean()))
                hits[w]["kind"].append(float((cat.kind[top] == kind).mean()))
    return {w: dict(colour=float(np.mean(v["colour"])), kind=float(np.mean(v["kind"])), n=len(v["colour"]))
            for w, v in hits.items() if v["colour"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--posts", type=int, default=600, help="photos per split")
    args = ap.parse_args()
    from fg.vision.embedder import FashionEmbedder
    from fg.vision.segmentation import GarmentSegmenter

    cat, emb, seg = Catalog(), FashionEmbedder(), GarmentSegmenter()
    folder = settings.data_dir / "raw" / "fashion144k" / "Fashion144k_v1" / "photos"
    meta = np.load(settings.data_dir / "processed" / "fashion144k_meta.npz", allow_pickle=True)
    rng = np.random.default_rng(0)
    split = {}
    for part in ("valid", "test"):
        names = [str(n) for n, s in zip(meta["names"], meta["split"]) if s == part and parse_street_name(str(n))]
        split[part] = [names[i] for i in rng.permutation(len(names))[:args.posts]]
    val = measure(split["valid"], cat, seg, emb, folder)
    if not val:
        raise SystemExit("No garment could be cut out: are the photos and the segmenter in place?")
    best = max(val, key=lambda w: val[w]["colour"] + val[w]["kind"])
    test = measure(split["test"], cat, seg, emb, folder)
    for w in WEIGHTS:
        print(f"weight {w:3.1f}  colour@10 {test[w]['colour']:.3f}  kind@10 {test[w]['kind']:.3f}  (n={test[w]['n']})")
    weight_path().write_text(json.dumps(dict(weight=best, valid=val, test=test), indent=1))
    print(f"chosen on validation: {best} → {weight_path()}")


if __name__ == "__main__":
    main()
