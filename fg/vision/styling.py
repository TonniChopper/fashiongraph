"""Styling vocabulary + detectors — what a stylist would point at, in three layers:

* ``technique`` — 24 curated stylist devices (asymmetry, draping, a cinched belt, cut-outs, distressing,
  a wrap closure, an oversized fit…), each a union of Fashionpedia expert labels;
* ``detail`` — every Fashionpedia garment-part category and fine-grained attribute with enough
  examples (~250: lapel and collar types, sleeve types, necklines, silhouettes, waistlines, lengths,
  openings, finishing techniques, patterns, materials, accessories);
* ``move`` — styling moves no dataset labels (layering, a half-tuck, rolled sleeves, a popped collar,
  tonal dressing, print mixing, a statement accessory, hair and makeup…), detected zero-shot from a
  text prompt and calibrated on Fashionpedia's image distribution. Weaker; shown as hints.

Techniques and details are linear probes on the frozen FashionSigLIP embedding trained on Fashionpedia
(``experiments/styling_eval.py``); runtime is pure numpy.

    det = StylingDetector.load()
    det.detect(look_embedding, kind="technique")   # -> [("draped", "draping, gathering or ruching", 0.83), ...]
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from fg.config import settings

#: key -> (label shown to people / text prompt, Fashionpedia attribute names, Fashionpedia category names)
TECHNIQUES: dict[str, tuple[str, list[str], list[str]]] = {
    "asymmetric": ("an asymmetric cut", ["asymmetrical", "asymmetric (neckline)", "one shoulder"], []),
    "draped": ("draping, gathering or ruching", ["ruched", "gathering", "smocking", "cowl (neck)"], []),
    "pleated": ("pleats", ["pleat"], []),
    "ruffles": ("ruffles or tiers", ["tiered"], ["ruffle"]),
    "belted": ("a belt at the waist", [], ["belt"]),
    "cutout": ("cut-outs or slits", ["cutout", "slit"], []),
    "distressed": ("distressed or frayed fabric", ["distressed", "frayed"], []),
    "quilted": ("quilted fabric", ["quilted"], []),
    "embellished": ("beading, sequins or appliqué", ["bead(a)", "sequin(a)", "applique(a)", "rivet(a)"],
                    ["bead", "sequin", "applique", "rivet"]),
    "fringe": ("fringe or tassels", [], ["fringe", "tassel"]),
    "bow": ("a bow", [], ["bow"]),
    "wrap": ("a wrap closure", ["wrapping", "surplice (neck)", "crossover (neck)"], []),
    "double_breasted": ("double-breasted tailoring", ["double breasted"], []),
    "lapels": ("tailored lapels", [], ["lapel"]),
    "hood": ("a hood", [], ["hood"]),
    "oversized": ("an oversized, loose fit", ["oversized", "loose (fit)", "baggy"], []),
    "tight": ("a tight, body-skimming fit", ["tight (fit)"], []),
    "high_waist": ("a high waist", ["high waist", "empire waistline"], []),
    "dropped_waist": ("a dropped waist", ["dropped waistline", "low waist"], []),
    "off_shoulder": ("off-the-shoulder or one-shoulder", ["off-the-shoulder", "one shoulder"], []),
    "plunging": ("a plunging neckline", ["plunging (neckline)"], []),
    "high_neck": ("a turtleneck or high neck", ["turtle (neck)", "high (neck)"], []),
    "peplum": ("a peplum", ["peplum"], []),
    "patterned": ("a bold print (floral, stripes, check, dots)",
                  ["floral", "stripe", "check", "dot", "geometric", "abstract", "paisley", "camouflage",
                   "houndstooth (pattern)", "plant", "chevron", "argyle"], []),
}

#: Styling moves with no dataset labels: key -> prompt phrase ("an outfit with …" / "a person with …").
MOVES: dict[str, str] = {
    # layering and how pieces are worn
    "layering": "several layers worn on top of each other",
    "open_layer": "an open shirt or jacket worn over a top",
    "shoulder_drape": "a jacket draped over the shoulders",
    "tied_waist": "a shirt or sweater tied around the waist",
    "tucked": "a top neatly tucked into the waistband",
    "half_tuck": "a loose half-tucked front tuck",
    "rolled_sleeves": "sleeves rolled or pushed up",
    "popped_collar": "a turned-up popped collar",
    "cuffed_hems": "cuffed, rolled-up trouser or jean hems",
    "unbuttoned": "a shirt left unbuttoned at the collar",
    "tie_front": "a knotted tie-front top",
    "shirt_under_knit": "a shirt collar peeking out from under a sweater",
    "dress_over_trousers": "a dress or long tunic worn over trousers",
    "tights_shorts": "tights worn with shorts or a short skirt",
    "socks_visible": "visible statement socks",
    "boots_bare_legs": "bare legs with boots",
    # colour and pattern
    "monochrome": "a head-to-toe single-colour monochrome look",
    "tonal": "tonal dressing in shades of one colour",
    "neutral_palette": "an all-neutral beige, cream and camel palette",
    "all_black": "an all-black outfit",
    "colour_block": "bold colour blocking",
    "pop_of_colour": "a neutral outfit with a single pop of bright colour",
    "clashing": "deliberately clashing colours",
    "print_mixing": "mixed prints worn together",
    "texture_mixing": "contrasting textures like leather with knit or silk with denim",
    "denim_on_denim": "denim on denim",
    "matching_set": "a matching two-piece co-ord set",
    "pastels": "a soft pastel palette",
    # proportion
    "wide_volume": "voluminous, wide proportions",
    "big_top_slim_bottom": "an oversized top with slim trousers",
    "fitted_top_wide_bottom": "a fitted top with wide-leg trousers",
    "cropped_proportion": "a cropped top showing the waist",
    "long_line": "a long lean column silhouette",
    # mix of registers
    "high_low": "a formal piece mixed with casual streetwear",
    "sporty_mix": "sportswear mixed with tailoring",
    "suit_with_sneakers": "a suit worn with sneakers",
    "vintage_mix": "vintage pieces mixed with modern ones",
    "minimal": "a minimal, pared-back look",
    "maximal": "a maximalist, heavily styled look",
    # accessories as styling
    "statement_accessory": "one oversized statement accessory",
    "statement_shoes": "statement shoes as the focal point",
    "stacked_jewellery": "stacked layered necklaces or bracelets",
    "statement_earrings": "big statement earrings",
    "sunglasses": "sunglasses",
    "hat": "a hat as part of the look",
    "scarf_styled": "a scarf styled around the neck or head",
    "bag_accent": "a bag as the colour accent",
    "contrast_belt": "a contrasting belt over a coat or dress",
    "gloves": "gloves as an accessory",
    # hair and makeup — the whole image
    "slicked_hair": "slicked-back hair",
    "updo": "hair in a sleek bun or updo",
    "messy_hair": "messy, textured undone hair",
    "long_loose_hair": "long loose flowing hair",
    "short_crop": "a short cropped haircut",
    "bold_hair_colour": "brightly dyed hair",
    "red_lip": "a bold red lip",
    "graphic_liner": "graphic winged eyeliner",
    "smoky_eye": "a smoky eye makeup",
    "no_makeup": "fresh no-makeup makeup",
    "tattoos": "visible tattoos",
}

#: Fashionpedia labels that are defaults or carry no styling information.
_SKIP_DETAILS = {"symmetrical", "set-in sleeve", "plain (pattern)", "no waistline", "normal waist",
                 "regular (fit)", "no special manufacturing technique", "no non-textile material", "no opening",
                 "lining", "sleeve", "neckline", "shoe", "pocket", "zipper", "fly (opening)", "zip-up"}

KINDS = ("technique", "detail", "move")
_PERSON_MOVES = {"slicked_hair", "updo", "messy_hair", "long_loose_hair", "short_crop", "bold_hair_colour",
                 "red_lip", "graphic_liner", "smoky_eye", "no_makeup", "tattoos"}


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def fashionpedia_vocab(json_path: str | Path, min_images: int = 80) -> list[dict]:
    """Every informative Fashionpedia attribute/category with >= *min_images* images, as detail entries."""
    d = json.load(open(json_path))
    per_img_a, per_img_c = {}, {}
    for an in d["annotations"]:
        per_img_c.setdefault(an["image_id"], set()).add(an["category_id"])
        per_img_a.setdefault(an["image_id"], set()).update(an["attribute_ids"])
    out = []
    for kind, items, per in (("attr", d["attributes"], per_img_a), ("cat", d["categories"], per_img_c)):
        for it in items:
            n = sum(it["id"] in s for s in per.values())
            if it["name"] in _SKIP_DETAILS or n < min_images:
                continue
            group = it.get("supercategory", "")
            out.append(dict(key=f"{kind}_{slug(it['name'])}", label=it["name"], group=group,
                            attrs=[it["name"]] if kind == "attr" else [], cats=[it["name"]] if kind == "cat" else []))
    return out


def vocab_path() -> Path:
    return Path("data/processed/styling_vocab.json")


def load_vocab() -> list[dict]:
    """The full vocabulary (techniques + details + moves), as written by ``styling_eval.py labels``."""
    p = vocab_path()
    if p.exists():
        return json.load(open(p))
    return ([dict(key=k, label=l, kind="technique") for k, (l, _, _) in TECHNIQUES.items()]
            + [dict(key=k, label=l, kind="move") for k, l in MOVES.items()])


def prompt(entry: dict) -> str:
    if entry["key"] in _PERSON_MOVES:
        return f"a person with {entry['label']}"
    return f"an outfit with {entry['label']}"


def prompts(vocab: list[dict] | None = None) -> list[str]:
    return [prompt(e) for e in (vocab or load_vocab())]


def _default_path() -> Path:
    return settings.embeddings_dir / "styling_detectors.npz"


class StylingDetector:
    """One linear scorer per vocabulary entry on the L2-normalised embedding (probes and calibrated
    zero-shot moves share the same form: p = sigmoid(x·w + b), fires at p >= threshold)."""

    def __init__(self, keys, W, b, thresholds, labels=None, kinds=None):
        self.keys = list(keys)
        self.W = np.asarray(W, np.float64)          # (T, D)
        self.b = np.asarray(b, np.float64)          # (T,)
        self.thr = np.asarray(thresholds, np.float64)
        self.labels = list(labels) if labels is not None else [TECHNIQUES[k][0] for k in self.keys]
        self.kinds = np.array(kinds if kinds is not None else ["technique"] * len(self.keys))

    def proba(self, emb: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(emb, np.float64))
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        return 1 / (1 + np.exp(-np.clip(X @ self.W.T + self.b, -40, 40)))

    def detect(self, emb: np.ndarray, k: int = 5, kind: str | None = None) -> list[tuple[str, str, float]]:
        """Entries (optionally of one *kind*) whose probability passes their threshold, strongest first."""
        p = self.proba(emb)[0]
        hits = [(self.keys[i], self.labels[i], round(float(p[i]), 2)) for i in np.argsort(-p)
                if p[i] >= self.thr[i] and (kind is None or self.kinds[i] == kind)]
        return hits[:k]

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else _default_path()
        np.savez(p, keys=np.array(self.keys), W=self.W, b=self.b, thresholds=self.thr,
                 labels=np.array(self.labels), kinds=self.kinds)
        return p

    @classmethod
    def load(cls, path: str | Path | None = None) -> "StylingDetector":
        p = Path(path) if path else _default_path()
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run experiments/styling_eval.py")
        d = np.load(p, allow_pickle=False)
        keys = [str(k) for k in d["keys"]]
        labels = [str(x) for x in d["labels"]] if "labels" in d else None
        kinds = [str(x) for x in d["kinds"]] if "kinds" in d else None
        return cls(keys, d["W"], d["b"], d["thresholds"], labels, kinds)
