"""
Build publication figures for the taste study from the committed results JSONs.
Outputs PNG (300 dpi) + PDF into experiments/paper/figures/.

    python experiments/make_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "experiments/paper/figures"
RES = "experiments/out"
os.makedirs(OUT, exist_ok=True)

INK = "#1a1a1a"
SCARLET = "#c8102e"
GREY = "#9aa0a6"
BLUE = "#2b6cb0"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "figure.dpi": 120,
})


def load(name):
    return json.load(open(os.path.join(RES, name)))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  {name}")


def fig_ladder():
    cb = load("confound_baseline_results.json")
    fc = load("frozen_critic_results.json")
    cp = load("concept_probe_results.json")
    rc = load("rich_concept_probe_results.json")
    chance = cb["image_disjoint"]["majority_baseline"]
    ceiling = cb["honest_ceiling_interannotator"]
    rows = [
        ("Chance (majority)", chance, GREY),
        ("Photo confounds only", cb["image_disjoint"]["confound_accuracy"], GREY),
        ("VLM aesthetic dims (AesRec)", rc["dims_head_accuracy"], GREY),
        ("Zero-shot style concepts", cp["concept_head_accuracy"], BLUE),
        ("Frozen FashionSigLIP critic", fc["frozen_accuracy"], SCARLET),
    ]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for yi, (_, v, _) in zip(y, rows):
        ax.text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=10)
    ax.axvline(ceiling, color=INK, ls="--", lw=1.3)
    ax.text(ceiling + 0.002, -0.75, f"human agreement {ceiling:.3f}",
            color=INK, fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0.5, 0.76); ax.set_xlabel("Surrey pairwise accuracy (image-disjoint)")
    ax.set_title("Taste, not lighting: what predicts human preference", loc="left",
                 fontweight="bold")
    save(fig, "fig1_ladder")


def fig_pca_sweep():
    fc = load("frozen_critic_results.json")
    sweep = fc["pca_sweep"]
    order = ["None", "64", "128", "256"]
    xs = [k for k in order if k in sweep]
    ys = [sweep[k] for k in xs]
    labels = ["768\n(full)" if k == "None" else k for k in xs]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(range(len(xs)), ys, "-o", color=SCARLET, lw=2, ms=7)
    for i, v in enumerate(ys):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(fc["confound_floor"], color=GREY, ls="--", lw=1.2)
    ax.text(0, fc["confound_floor"] - 0.012, "confound floor", color=GREY, fontsize=9)
    ax.axhline(fc["human_ceiling"], color=INK, ls="--", lw=1.2)
    ax.text(0, fc["human_ceiling"] + 0.004, "human agreement", color=INK, fontsize=9)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(labels)
    ax.set_xlabel("PCA dimensions of frozen features")
    ax.set_ylabel("pairwise accuracy")
    ax.set_title("The taste signal is low-rank", loc="left", fontweight="bold")
    save(fig, "fig2_pca_sweep")


def fig_context():
    e = load("context_eval_results.json")
    h = load("context_eval_hard_results.json")
    cats = ["formality", "occasion", "season", "overall"]
    easy = [e["per_axis"].get(c, {}).get("acc") if c != "overall"
            else e["overall_accuracy"] for c in cats]
    hard = [h["per_axis"].get(c, {}).get("acc") if c != "overall"
            else h["overall_accuracy"] for c in cats]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(cats)); w = 0.38
    ax.bar(x - w/2, [v or 0 for v in easy], w, label="opposite-pole (easy)",
           color=SCARLET)
    ax.bar(x + w/2, [v or 0 for v in hard], w, label="near-neighbour (hard)",
           color="#f3a1ad")
    ax.axhline(0.5, color=INK, ls="--", lw=1.3)
    ax.text(len(cats)-1.4, 0.51, "scalar-model control 0.500", fontsize=9)
    for xi, v in zip(x - w/2, easy):
        if v: ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    for xi, v in zip(x + w/2, hard):
        if v: ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylim(0.45, 1.0); ax.set_ylabel("context-conditional accuracy")
    ax.set_title("Taste is context-conditional — a scalar is stuck at 0.5",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "fig3_context")


def fig_personas():
    tp = load("taste_personas_results.json")
    labels = ["cross-taste\n(someone else's)", "consensus\n(pooled)",
              "personalised\n(own)"]
    vals = [tp["cross_taste_off"], tp["consensus_on_own"], tp["personalised_own"]]
    cols = [GREY, BLUE, SCARLET]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    x = np.arange(3)
    ax.bar(x, vals, color=cols, width=0.6)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=10)
    ax.axhline(tp["human_ceiling"] if "human_ceiling" in tp else 0.732,
               color=INK, ls="--", lw=1.2)
    ax.text(2.05, 0.735, "human agreement", fontsize=9, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0.55, 0.79); ax.set_ylabel("held-out accuracy")
    ax.set_title("Personalisation beats consensus: individual taste is real",
                 loc="left", fontweight="bold")
    save(fig, "fig4_personas")


def fig_cross_matrix():
    tp = load("taste_personas_results.json")
    M = np.array(tp["cross_matrix"])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(M, cmap="RdGy_r", vmin=0.5, vmax=M.max())
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(range(1, 11)); ax.set_yticklabels(range(1, 11))
    ax.set_xlabel("evaluated on annotator j"); ax.set_ylabel("taste of annotator i")
    ax.set_title("Cross-taste matrix (diagonal = own taste)", loc="left",
                 fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="accuracy")
    save(fig, "fig5_cross_matrix")


def fig_mixture():
    tm = load("taste_mixture_results.json")
    ks = sorted(int(k) for k in tm["by_k"])
    mix = [tm["by_k"][str(k)]["mixture_acc"] for k in ks]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.axhline(tm["consensus"], color=BLUE, ls="--", lw=1.3)
    ax.text(ks[0], tm["consensus"] - 0.006, "consensus (1 model)", color=BLUE, fontsize=9)
    ax.axhline(tm["personalised"], color=SCARLET, ls="--", lw=1.3)
    ax.text(ks[0], tm["personalised"] + 0.003, "personalised (10 models)",
            color=SCARLET, fontsize=9)
    ax.plot(ks, mix, "-o", color=INK, lw=2, ms=7)
    for k, v in zip(ks, mix):
        ax.text(k, v + 0.004, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(ks); ax.set_xlabel("number of taste personas (K)")
    ax.set_ylabel("held-out accuracy")
    ax.set_title("A few latent personas recover much of personalisation",
                 loc="left", fontweight="bold")
    save(fig, "fig6_mixture")


def fig_dim_r2():
    rc = load("rich_concept_probe_results.json")
    r2 = rc["dimension_r2_from_frozen"]
    items = sorted(r2.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]; vals = [v for _, v in items]
    cols = [SCARLET if v > 0.3 else (GREY if v > 0 else "#c9c9c9") for v in vals]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    y = np.arange(len(names))
    ax.barh(y, vals, color=cols, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + (0.01 if v >= 0 else -0.01), yi, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel("held-out $R^2$ decoding the dimension from frozen features")
    ax.set_title("Which aesthetic concepts live in the frozen space",
                 loc="left", fontweight="bold")
    save(fig, "fig7_dimension_r2")


if __name__ == "__main__":
    print("writing figures to", OUT)
    fig_ladder()
    fig_pca_sweep()
    fig_context()
    fig_personas()
    fig_cross_matrix()
    fig_mixture()
    fig_dim_r2()
    print("done.")
