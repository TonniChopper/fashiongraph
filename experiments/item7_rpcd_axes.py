"""
Item 7 (RPCD half) — mine concept axes from real critique language.

The paper's §5 uses ten hand-picked bipolar concepts. RPCD (~74k images, ~220k
natural-language critique comments) is a source of the vocabulary people actually
use to praise or fault an image. This selects, from a candidate bank of bipolar
aesthetic axes, the ones most *grounded in real critique* — ranked by how often
their terms appear in the RPCD comments — and writes a concepts.json that
concept_probe.py consumes via --concepts-file. The result is a data-driven concept
set to compare against the hand-picked ten (does grounded vocabulary explain more
of the frozen taste signal than ~24%?).

Runs on the M4 (needs the RPCD comments file downloaded). The frequency selection
is CPU-only; an optional LLM pass can propose new axes from sampled comments.

    # comments: a .txt (one comment per line) or a .csv with a 'comment' column
    python experiments/item7_rpcd_axes.py --comments rpcd_comments.txt \
        --top 12 --out experiments/out/rpcd_axes.json
    python experiments/concept_probe.py \
        --emb data/embeddings/surrey_fashionsiglip.npz \
        --concepts-file experiments/out/rpcd_axes.json \
        --out experiments/out/concept_probe_rpcd
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

# candidate bipolar aesthetic axes: name, positive terms, negative terms,
# positive prompt, negative prompt. Selection keeps the most-mentioned in RPCD.
BANK = [
    ("composition", ["composition", "framing", "balanced", "rule of thirds"],
     ["cluttered", "unbalanced", "crooked"],
     "a well-composed, balanced image", "a cluttered, unbalanced image"),
    ("colour", ["colour", "color", "vivid", "saturated", "tones"],
     ["dull", "washed out", "muddy"],
     "an image with vivid, harmonious colour", "an image with dull, muddy colour"),
    ("lighting", ["lighting", "light", "exposure", "contrast"],
     ["overexposed", "underexposed", "flat lighting"],
     "an image with beautiful lighting", "an image with poor, flat lighting"),
    ("sharpness", ["sharp", "crisp", "in focus", "detail"],
     ["blurry", "soft focus", "out of focus", "noisy"],
     "a sharp, crisp, detailed image", "a blurry, out-of-focus image"),
    ("subject", ["subject", "interesting", "compelling", "story"],
     ["boring", "bland", "no subject"],
     "an image with a compelling subject", "an image with a boring subject"),
    ("depth", ["depth", "bokeh", "background", "separation"],
     ["busy background", "distracting background"],
     "an image with pleasing depth and background separation",
     "an image with a busy, distracting background"),
    ("mood", ["mood", "atmosphere", "emotive", "dramatic"],
     ["lifeless", "no mood"],
     "an evocative, atmospheric image", "a lifeless image with no mood"),
    ("simplicity", ["minimal", "clean", "simple", "negative space"],
     ["busy", "chaotic", "cluttered"],
     "a clean, minimal, simple image", "a busy, chaotic image"),
    ("originality", ["original", "creative", "unique", "fresh"],
     ["cliché", "generic", "overdone"],
     "an original, creative image", "a generic, clichéd image"),
    ("processing", ["editing", "processing", "natural", "tasteful edit"],
     ["over-processed", "over-saturated", "heavy handed"],
     "a tastefully processed image", "an over-processed image"),
    ("balance", ["symmetry", "harmony", "balanced"],
     ["awkward", "off balance"],
     "a harmonious, balanced image", "an awkward, off-balance image"),
    ("timing", ["moment", "timing", "decisive", "candid"],
     ["missed moment", "static"],
     "an image that captures a decisive moment", "an image with a missed, static moment"),
]


def load_comments(path):
    if path.endswith(".csv"):
        import csv
        out = []
        with open(path, newline="") as fh:
            r = csv.DictReader(fh)
            col = "comment" if "comment" in (r.fieldnames or []) else (r.fieldnames or [""])[0]
            for row in r:
                out.append((row.get(col) or "").lower())
        return out
    return [l.lower() for l in open(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comments", required=True)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default="experiments/out/rpcd_axes.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    comments = load_comments(args.comments)
    blob = "\n".join(comments)
    print(f"{len(comments)} comments loaded")

    scored = []
    for name, pos, neg, pp, npr in BANK:
        c = sum(len(re.findall(r"\b" + re.escape(t) + r"\b", blob)) for t in pos + neg)
        scored.append((c, name, pp, npr))
    scored.sort(reverse=True)
    keep = [[n, pp, npr] for c, n, pp, npr in scored[:args.top]]

    print("selected axes (by RPCD mention count):")
    for c, n, _, _ in scored[:args.top]:
        print(f"  {n:14s} mentions={c}")
    json.dump(keep, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}  ({len(keep)} axes) — feed to concept_probe --concepts-file")


if __name__ == "__main__":
    main()
