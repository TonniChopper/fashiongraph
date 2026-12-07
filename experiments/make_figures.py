"""
Publication figures for the taste study (v2 protocol), from the results JSONs in experiments/out/.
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


def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std())


def hbars(ax, rows, ceiling, xlabel, xlim):
    y = np.arange(len(rows))
    m = [ms(r[1])[0] for r in rows]
    s = [ms(r[1])[1] for r in rows]
    ax.barh(y, m, xerr=s, color=[r[2] for r in rows], height=0.6,
            error_kw=dict(ecolor="#555", capsize=3, lw=1))
    for yi, v, e in zip(y, m, s):
        ax.text(v + e + 0.003, yi, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(ceiling, color=INK, ls="--", lw=1.3)
    ax.text(ceiling + 0.002, len(rows) - 0.4, f"9 people predict the 10th: {ceiling:.3f}", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(*xlim); ax.set_xlabel(xlabel)


def fig_ladder():
    r = load("taste_v2_results.json")
    L, Z = r["ladder"], r["zoo"]
    rows = [
        ("Photo confounds (10)", L["photo confounds (10)"]["acc"], GREY),
        ("Aesthetic-model scores (4)", Z["_aesthetic_scores_floor"]["scores"], GREY),
        ("Confounds + aesthetic scores", Z["_aesthetic_scores_floor"]["scores_plus_confounds"], GREY),
        ("Dataset labels (15)", L["body+top+bottom labels (15)"]["acc"], BLUE),
        ("Confounds + labels", L["confounds + labels"]["acc"], BLUE),
        ("Frozen FashionSigLIP", L["frozen FashionSigLIP, PCA-256"]["acc"], SCARLET),
        ("Counterfactual factorisation", L["counterfactual factorisation (outfit ⊕ body)"]["acc"], SCARLET),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    hbars(ax, rows, r["ceilings"]["loo_majority"], "held-out individual votes (base-photo-disjoint, 10 splits)",
          (0.48, 0.72))
    ax.set_title("What predicts a person's vote", loc="left", fontweight="bold")
    save(fig, "fig1_ladder")


def fig_zoo():
    Z = load("taste_v2_results.json")["zoo"]
    enc = [("FashionSigLIP", "FashionSigLIP", SCARLET), ("DINOv2", "timm_vit_base_patch14_dinov2_lvd142m", BLUE),
           ("OpenCLIP B/16", "openclip_vit_b_16_laion400m_e32", BLUE), ("SigLIP-384", "timm_vit_base_patch16_siglip_384", BLUE),
           ("NIMA", "nima", GREY), ("Qwen2.5-VL (9-bin)", "vlm_qwen2_5vl_7b", GREY), ("MUSIQ", "musiq_ava", GREY),
           ("LAION-aes", "laion_aes", GREY), ("TOPIQ-IAA", "topiq_iaa_res50", GREY)]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    y = np.arange(len(enc))[::-1]
    for yi, (lab, k, c) in zip(y, enc):
        m, s = ms(Z[k]["plain"])
        ax.barh(yi + 0.18, m, 0.34, xerr=s, color=c, error_kw=dict(ecolor="#555", capsize=2, lw=1))
        ax.text(m + s + 0.003, yi + 0.18, f"{m:.3f}", va="center", fontsize=8)
        if Z[k].get("score_only"):
            m2, s2 = ms(Z[k]["score_only"])
            ax.barh(yi - 0.18, m2, 0.34, xerr=s2, color="white", edgecolor=c, hatch="///",
                    error_kw=dict(ecolor="#555", capsize=2, lw=1))
            ax.text(m2 + s2 + 0.003, yi - 0.18, f"{m2:.3f}", va="center", fontsize=8)
    ax.axvline(0.5, color=GREY, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([e[0] for e in enc])
    ax.set_xlim(0.45, 0.70); ax.set_xlabel("held-out individual votes")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREY, label="linear head on the model's features"),
                       Patch(facecolor="white", edgecolor=GREY, hatch="///", label="the model's own aesthetic score")],
              frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Aesthetic models do not see fashion taste", loc="left", fontweight="bold")
    save(fig, "fig2_zoo")


def fig_context():
    c = load("context_v2_results.json")["by"]
    keys = [k for k in c if " / " in k]
    short = {"cold vs hot": "cold\nvs hot", "formal vs athletic": "formal\nvs athletic",
             "traditional vs athletic": "traditional\nvs athletic", "casual_not_athletic vs athletic": "casual\nvs athletic",
             "cold vs mild_not_cold": "cold\nvs mild", "formal vs casual_not_formal": "formal\nvs casual",
             "hot vs mild_not_hot": "hot\nvs mild"}
    labels = [("easy: " if k.startswith("easy") else "hard: ") + short.get(k.split(" / ")[1], k.split(" / ")[1]) for k in keys]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    x = np.arange(len(keys)); w = 0.38
    pair = [c[k]["pair"] for k in keys]; group = [c[k]["group"] for k in keys]
    ax.bar(x - w / 2, pair, w, color=SCARLET, label="pair (per image)")
    ax.bar(x + w / 2, group, w, color="#f3a1ad", label="group (all four comparisons)")
    for xi, v in zip(x - w / 2, pair): ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    for xi, v in zip(x + w / 2, group): ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(0.5, color=INK, ls="--", lw=1.1, label="per-image scalar or text prior (pair)")
    ax.axhline(1 / 6, color=GREY, ls=":", lw=1.1, label="group chance")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.18); ax.set_ylabel("accuracy")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
    ax.set_title("Context is read from the image, not from the phrasing", loc="left", fontweight="bold")
    save(fig, "fig4_context")


def fig_personal():
    r = load("taste_v2_results.json")
    P = r["personal"]["factorised (outfit ⊕ body)"]
    rows = [("someone else's taste", "someone else's taste", GREY), ("consensus", "consensus (1 model)", BLUE),
            ("hard personas K=3", "hard personas, K=3", GREY), ("hard personas K=4", "hard personas, K=4", GREY),
            ("taste field r=1 (2 numbers)", "taste field, rank 1 (2 numbers/person)", SCARLET),
            ("taste field r=2 (3 numbers)", "taste field, rank 2 (3 numbers/person)", SCARLET),
            ("taste field r=3 (4 numbers)", "taste field, rank 3 (4 numbers/person)", SCARLET),
            ("own full model", "own taste (10 full models)", INK)]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    hbars(ax, [(a, P[b], c) for a, b, c in rows], r["ceilings"]["loo_majority"], "held-out votes of the same person",
          (0.55, 0.75))
    ax.set_title("Taste is personal, and a few numbers per person carry it", loc="left", fontweight="bold")
    save(fig, "fig5_personal")


def fig_fewshot():
    F = load("taste_v2_results.json")["fewshot"]
    c0 = F["consensus of the other nine"]["0"]
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    for name, col, lab in [("population prior over people", SCARLET, "prior over people (ours)"),
                           ("pick one of 3 hard personas", GREY, "pick one of 3 personas"),
                           ("their k votes alone", BLUE, "their votes alone")]:
        ks = sorted(int(k) for k in F[name]); ys = [F[name][str(k)] for k in ks]
        ax.plot(ks, ys, "-o", color=col, lw=2, ms=5, label=lab)
    ax.axhline(c0, color=INK, ls="--", lw=1.1)
    ax.text(10, c0 + 0.003, f"consensus of the other nine {c0:.3f}", fontsize=9)
    ax.set_xscale("log"); ax.set_xticks([10, 20, 40, 80, 160, 640]); ax.set_xticklabels([10, 20, 40, 80, 160, 640])
    ax.set_xlabel("votes from the new person (k)"); ax.set_ylabel("held-out votes")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Cold start: a prior over how people differ", loc="left", fontweight="bold")
    save(fig, "fig6_fewshot")


def fig_named():
    N = load("name_directions_results.json"); T = load("taste_v2_results.json")
    floor = ms(T["ladder"]["photo confounds (10)"]["acc"])[0]
    frozen = ms(N["frozen_head"])[0]
    ks = sorted(int(k) for k in N["consensus_accuracy_by_k"])
    m = [ms(N["consensus_accuracy_by_k"][str(k)])[0] for k in ks]
    s = [ms(N["consensus_accuracy_by_k"][str(k)])[1] for k in ks]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.errorbar(ks, m, yerr=s, fmt="-o", color=SCARLET, lw=2, ms=5, capsize=3)
    for k, v in zip(ks, m):
        ax.text(k, v + 0.006, f"{100 * (v - floor) / (frozen - floor):.0f}%", ha="center", fontsize=8)
    ax.axhline(frozen, color=INK, ls="--", lw=1.1); ax.text(1, frozen + 0.003, f"opaque frozen head {frozen:.3f}", fontsize=9)
    ax.axhline(floor, color=GREY, ls="--", lw=1.1); ax.text(1, floor + 0.003, f"photo-confound floor {floor:.3f}", fontsize=9, color=GREY)
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks)
    ax.set_xlabel("number of named KG concepts (k)"); ax.set_ylabel("held-out votes")
    ax.set_title("Most of the consensus can be said in KG words", loc="left", fontweight="bold")
    save(fig, "fig3_named")


def fig_polarisation():
    p = os.path.join(RES, "polarisation_results.json")
    if not os.path.exists(p):
        print("  (no polarisation_results.json — skipping fig7)")
        return
    R = json.load(open(p))["rows"]
    rows = [("embedding distance", "edist", GREY), ("confound-only margin", "confounds", GREY),
            ("field spread (logits)", "spread_logit", BLUE), ("field spread", "spread", BLUE),
            ("consensus margin", "margin", SCARLET), ("margin + spread", "margin+spread", SCARLET)]
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    y = np.arange(len(rows))
    m = [ms(R[k]["auroc"])[0] for _, k, _ in rows]; sd = [ms(R[k]["auroc"])[1] for _, k, _ in rows]
    ax.barh(y, m, xerr=sd, color=[c for *_, c in rows], height=0.6, error_kw=dict(ecolor="#555", capsize=3, lw=1))
    for yi, v, e in zip(y, m, sd): ax.text(v + e + 0.004, yi, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(0.5, color=INK, ls="--", lw=1.1)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0.45, 0.70)
    ax.set_xlabel("AUROC: split panel (≤6/10) vs near-unanimous (≥8/10), unseen photos")
    ax.set_title("Which pairs will divide a panel", loc="left", fontweight="bold")
    save(fig, "fig7_polarisation")


def fig_transfer():
    """Fig. 8: what transfers off Surrey. Accuracy on decisive votes with 95% cluster-bootstrap CIs."""
    t = load("team_eval_results.json")["predictors"]
    rows = [("Surrey head (consensus)", "Surrey head"),
            ("joint head (Surrey + street)", "shipped joint head"),
            ("street ridge (Chictopia)", "street ridge (Chictopia, beyond fans)"),
            ("Claude rater", "claude-a (where it voted)")]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.axvspan(0.572, 0.633, color=GREY, alpha=0.18, lw=0)
    ax.text(0.5745, len(rows) - 0.35, "team: person vs person … person vs rest", fontsize=8, color="#555")
    ax.axvline(0.5, color=INK, lw=1)
    for k, (label, key) in enumerate(rows):
        y = len(rows) - 1 - k
        for dy, src, col, name in ((0.15, "pilot", BLUE, "runway pilot (1 rater)"),
                                   (-0.15, "team", SCARLET, "team panel (5 raters)")):
            r = t[src].get(key)
            if isinstance(r, dict):
                r = r.get("all")
            if not r:
                continue
            m, lo, hi, n = r
            ax.errorbar(m, y + dy, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=5,
                        capsize=3, lw=1.2, label=name if k == 0 else None)
            ax.text(hi + 0.006, y + dy, f"{m:.2f}", va="center", fontsize=8, color=col)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0.36, 0.74); ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("accuracy on decisive votes (95% CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, frameon=False)
    save(fig, "fig8_transfer")


def fig_vote_value():
    """Fig. 9: learning curves from a target's own votes, with zero-shot models as horizontal marks."""
    R = load("vote_value_results.json")
    panels = [("surrey", "Surrey annotator (in-domain target)",
               [("consensus of the other nine (in-domain)", "consensus of the other nine", SCARLET),
                ("Chictopia street head (cross-domain)", "street-crowd head", BLUE)]),
              ("pilot", "Runway rater, within-show pairs (n = 1)",
               [("Surrey head (cross-domain)", "Surrey head", SCARLET),
                ("joint head (cross-domain)", "joint head", BLUE),
                ("Claude's head (same domain, model rater)", "Claude-vote head", GREY)])]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=False)
    try:   # Surrey panel: the bootstrap run (5 splits, CIs) supersedes the first pass
        C3 = load("review_checks3_results.json")["vev_ci"]
        R["surrey"] = {"from scratch": {k: [v] for k, v in C3["curve"].items()},
                       "consensus of the other nine (in-domain)": {"0": [C3["consensus_zero_shot"]]},
                       "Chictopia street head (cross-domain)": {"0": [C3["street_zero_shot"]]}}
    except (FileNotFoundError, KeyError):
        pass
    for ax, (key, title, srcs) in zip(axes, panels):
        sc = R[key]["from scratch"]
        ks = sorted(int(k) for k in sc)
        ax.plot(ks, [sc[str(k)][0] for k in ks], "-o", color=INK, ms=4, label="own votes only")
        for name, label, col in srcs:
            v = R[key][name]["0"][0]
            ax.axhline(v, color=col, ls="--", lw=1.3)
            ax.text(ks[0], v + 0.004, f"{label}: {v:.2f}", color=col, fontsize=8)
        ax.axhline(0.5, color="#bbb", lw=0.8)
        ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks)
        ax.set_xlabel("own votes used for training (k)"); ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("held-out accuracy")
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    save(fig, "fig9_vote_value")


if __name__ == "__main__":
    print("writing figures to", OUT)
    fig_ladder(); fig_zoo(); fig_context(); fig_personal(); fig_fewshot(); fig_named(); fig_polarisation(); fig_transfer(); fig_vote_value()
    print("done.")
