"""
Experiment 5 (step 1) — VLM aesthetic-dimension scoring of Surrey images
========================================================================

Adopts the AesRec (2026) professional aesthetic taxonomy to replace our ad-hoc
zero-shot concept axes (which explained only ~24% of the frozen taste signal).
The local vision model (qwen2.5vl:7b via Ollama) scores every Surrey look on the
8 outfit-level dimensions AesRec grounds in apparel-quality standards, each
1.0-10.0. The scores feed rich_concept_probe.py.

Runs on the M4 (needs `ollama serve` + the vision model). Resumable: re-running
skips already-scored images.

    python experiments/score_aesthetic_dims.py \
        --surrey data/raw/surrey-aesthetics \
        --out    data/embeddings/surrey_aes_dims.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

# AesRec outfit-level dimensions (name -> short rubric shown to the VLM)
DIMENSIONS = {
    "silhouette":      "shape, cut, fit and proportion of the outfit on the body",
    "chromaticity":    "colour choice, saturation and how colours work together",
    "materiality":     "apparent fabric quality, texture and material richness",
    "craftsmanship":   "construction quality, tailoring, finish and detailing",
    "wearability":     "practicality and how flattering/comfortable it looks to wear",
    "stylistic_synergy": "how coherently the pieces combine into one intentional style",
    "visual_harmony":  "overall balance, rhythm and visual pleasingness",
    "overall_impression": "overall aesthetic quality / taste of the complete look",
}

PROMPT = (
    "You are a professional fashion aesthetics evaluator. Rate the outfit worn "
    "by the person in this image on each dimension below, from 1.0 (poor) to "
    "10.0 (excellent), one decimal place. Judge aesthetics only; ignore image "
    "resolution, background and photo quality.\n\n"
    + "\n".join(f"- {k}: {v}" for k, v in DIMENSIONS.items())
    + "\n\nReturn ONLY a JSON object mapping each dimension name to its number, "
    "no prose."
)


def parse_scores(text):
    """Tolerant JSON extraction -> {dim: float} or None."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        raw = json.loads(m.group(0))
    except Exception:
        return None
    out = {}
    for k in DIMENSIONS:
        v = raw.get(k)
        if isinstance(v, (int, float)):
            out[k] = float(v)
        elif isinstance(v, str):
            mm = re.search(r"[\d.]+", v)
            if mm:
                out[k] = float(mm.group(0))
    return out if len(out) == len(DIMENSIONS) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surrey", default="data/raw/surrey-aesthetics")
    ap.add_argument("--out", default="data/embeddings/surrey_aes_dims.json")
    ap.add_argument("--limit", type=int, default=0, help="scoring cap (0 = all)")
    args = ap.parse_args()

    from fg.llm.factory import get_llm
    from fg.llm.base import Message, encode_image

    img_dir = os.path.join(args.surrey, "images")
    names = sorted(f for f in os.listdir(img_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if args.limit:
        names = names[:args.limit]

    scores = {}
    if os.path.exists(args.out):
        scores = json.load(open(args.out))
        print(f"resuming: {len(scores)} already scored")

    llm = get_llm(vision=True)
    todo = [n for n in names if n not in scores]
    print(f"scoring {len(todo)} images on {len(DIMENSIONS)} AesRec dimensions…")
    t0 = time.time()
    for i, n in enumerate(todo):
        b64 = encode_image(os.path.join(img_dir, n))
        try:
            reply = llm.chat([Message("user", PROMPT, images=[b64])],
                             temperature=0.0, max_tokens=200)
            s = parse_scores(reply)
        except Exception as e:  # noqa: BLE001
            s = None
            print(f"  ! {n}: {e}")
        if s:
            scores[n] = s
        if (i + 1) % 25 == 0:
            json.dump(scores, open(args.out, "w"))
            print(f"  {i+1}/{len(todo)}  ok={len(scores)}  ({time.time()-t0:.0f}s)")
    json.dump(scores, open(args.out, "w"))
    print(f"done: {len(scores)}/{len(names)} scored -> {args.out}")


if __name__ == "__main__":
    main()
