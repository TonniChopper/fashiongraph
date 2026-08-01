# Does the Machine Have Taste, or Just Good Lighting?
### Fashion aesthetic preference as confound-controlled, context-conditional, structured disagreement

**Draft — FashionGraph taste study.** All numbers are produced by the scripts in
`experiments/` and the committed `*_results.json`; figures by `make_figures.py`.

---

## Abstract

Computational models of fashion "aesthetics" almost always collapse human
judgment into a single number — a beauty score — and validate it against an
averaged panel. We argue this is the wrong object twice over: a scalar aesthetic
score is (i) *confounded* with photographic production value, and (ii) blind to
the two things that actually make taste taste — that it is **conditional on
context** and **structured by disagreement between people**. Using the Surrey
pairwise fashion-aesthetics dataset (1,064 looks, ~70k "which looks better"
judgments from 10 annotators) and a *frozen* FashionSigLIP encoder, we establish
a confound floor, show a linear taste signal exists above it but is largely
*tacit*, then reframe the problem: we demonstrate that a scalar model is provably
at chance on context-conditional minimal pairs, that individual taste is real and
learnable (personalisation beats consensus), and that taste is low-dimensional in
*personas* — a few latent taste-types recover much of the personalisation gain.
Several results are honest negatives, including that an explicit VLM aesthetic
scorer underperforms a linear read-out of the frozen encoder.

---

## 1. Introduction

Ask a stylist whether an outfit is "good" and they will not answer with a number.
They will say *"great idea, wrong shoes,"* or *"breaks the rule but pulls it
off."* Taste is not a point on a beauty axis; it is a judgment that depends on
**who** is judging and **for what**. Yet the dominant computational framing scores
an image on a single aesthetic scale, trained on averaged human ratings.

That framing carries a construct-validity risk that is rarely tested: on
photographs, an aesthetic score is easily confounded with brightness, sharpness,
resolution and production polish, so a "taste model" can be, in effect, a
professional-photography detector. Before claiming a model has taste we must show
its signal survives *separation from these confounds*.

We take that challenge seriously and, in doing so, arrive at a different object
of study. Our contributions:

1. **A confound floor.** Low-level photo features barely beat chance on Surrey
   (§4.1), so preference there is *semantic*, not production value.
2. **A frozen-feature taste critic, and its interpretability.** A linear head on
   frozen FashionSigLIP recovers most of the human-agreement signal (§4.2), but
   the signal is *low-rank* and *largely un-nameable*: neither zero-shot style
   concepts nor an explicit VLM aesthetic rubric captures it (§4.3).
3. **Taste is context-conditional.** On minimal pairs that hold the image fixed
   and change only the occasion, a scalar model is at 0.500 by construction while
   the encoder reaches 0.88 (0.64 on a hard near-neighbour variant) (§4.4).
4. **Taste is structured disagreement.** Modelling the raw per-annotator votes,
   individual taste is real and learnable — personalisation beats consensus
   (§4.5) — and taste is low-dimensional in a few latent **personas** (§4.6).

Several findings are deliberately reported as negatives; taken together they
argue for retiring the scalar beauty score in favour of a *confound-controlled,
context-conditional, disagreement-aware* account of machine taste.

---

## 2. Related work

**Pairwise fashion aesthetics.** The Surrey "Aesthetics Based on Fashion Images"
dataset [Simo-Serra-style pairwise setup, 2014] remains, to our knowledge, the
only public dataset combining *fashion* images, *pairwise* "which looks better"
judgments, and *per-annotator* votes. Newer efforts trade one of these away.

**VLM-scored aesthetics.** AesRec (2026) builds a large aesthetics-aligned outfit
dataset by having a vision-language model score outfits on 8 professional
dimensions, validated against averaged experts. This is the "average the panel,
let a VLM score" paradigm; it does not control confounds and does not model
disagreement — precisely the gaps we target. We reuse its taxonomy (§4.3) and
show the paradigm underperforms a linear frozen critic on human taste.

**Personalised aesthetics.** Per-user aesthetic modelling on *general* images
(e.g. personalised image-aesthetics benchmarks) shows individual taste is
learnable; we bring this to fashion and connect it to a mixture-of-personas.

**Frozen vs fine-tuned features.** Prior work shows fine-tuning a pretrained
encoder can distort its features under small data; consistent with this, an
earlier attempt to fine-tune the encoder for taste failed, and we deliberately
keep the encoder frozen throughout, reading only linear heads off it.

---

## 3. Data and setup

**Dataset.** Surrey: 1,064 rendered full-body looks across 120 configurations
(body-shape × top × bottom), with ~70,000 pairwise "which looks better" judgments
from 10 fashion-following annotators. Because it is a *controlled* set, it is
confound-*poor* by construction — an advantage for isolating taste, and a
limitation for external validity we return to in §6.

**Encoder.** Marqo-FashionSigLIP, used **frozen**; we cache 768-d image
embeddings and only ever fit linear heads (a Bradley-Terry utility
`u(x)=w·φ(x)`, `P(A≻B)=σ(u(A)−u(B))`).

**Protocol.** All accuracies are pairwise, on an **image-disjoint** split (images
in the test pairs are never seen in training), fixed seed.

**Ceiling.** Because most pairs are judged once, the naive "predict per-pair
majority" ceiling (0.946) is inflated. We use the honest ceiling: **inter-
annotator agreement on multiply-judged pairs = 0.732**. Chance (majority class)
is 0.537.

---

## 4. Experiments

### 4.1 A confound floor: photo quality is not taste

We fit the Bradley-Terry head on **only** low-level confounds (brightness,
contrast, colourfulness, saturation, sharpness, edge density, entropy,
resolution, aspect, warmth). It reaches **0.573**, barely above chance (0.537)
and far below human agreement (0.732). Low-level photo quality does *not* explain
Surrey preference; the human-agreed signal is semantic (Fig. 1, Table 1).

### 4.2 A frozen-feature taste critic — and it is low-rank

The *same* head on frozen FashionSigLIP reaches **0.684**, closing ~70% of the
confound→human gap, with the encoder untouched. Accuracy rises with PCA rank and
then *drops* at full 768-d (overfitting), so the taste signal occupies a compact
subspace (Fig. 2).

![Fig 1](figures/fig1_ladder.png)
*Figure 1. What predicts human preference (image-disjoint). Photo confounds and an
explicit VLM aesthetic scorer barely clear chance; a linear read-out of frozen
FashionSigLIP reaches 0.684, most of the way to human agreement (0.732).*

![Fig 2](figures/fig2_pca_sweep.png)
*Figure 2. The taste signal is low-rank: PCA-256 (0.684) beats full 768-d (0.589).*

### 4.3 What *is* the taste axis? Mostly tacit

Is the taste subspace nameable? Two probes say: only partly.

* **Zero-shot style concepts.** Ten FashionSigLIP text-concept axes (minimal↔
  ornate, tailored↔shapeless, …) fit a head of **0.599** — above confounds, but
  explaining only ~24% of the frozen signal.
* **Professional VLM rubric (AesRec).** Scoring each look 1–10 on AesRec's 8
  outfit dimensions with a 7B VLM and fitting the head gives **0.535** — *below*
  the confound floor. An explicit professional rubric is a *worse* taste
  predictor than a cheap linear direction in the frozen space.

Yet the frozen encoder *does* linearly encode several of those dimensions
(held-out R² decoding each dimension from features): colour and visual harmony
≈0.55, materiality/craftsmanship ≈0.3, but silhouette ≈0.01 and wearability <0
(Fig. 7). So some aesthetic concepts live in the representation (colour, harmony)
and some do not (silhouette); and even the ones that do are **not** what drives
human taste — taste lives in the tacit, distributed remainder.

![Fig 7](figures/fig7_dimension_r2.png)
*Figure 7. Which named aesthetic concepts are linearly present in frozen
FashionSigLIP. Colour and harmony are strongly decodable; silhouette and
wearability are not.*

### 4.4 Taste is context-conditional — a scalar cannot be

We build **minimal pairs**: the same image with two contexts (occasions), where
the garment suits one and not the other, with ground truth from dataset labels
(never the model under test). A per-image beauty/confound scalar scores both
contexts identically — **0.500 by construction**. FashionSigLIP's image-text
compatibility reaches **0.880** overall (Fig. 3, Table 2). On a *hard* variant
where the wrong context is a near neighbour (beach vs *warm spring*; formal
wedding vs *smart-casual dinner*), accuracy drops to **0.639** — still well above
0.5. Much of the easy score was coarse recognition, but a real, weaker
fine-grained appropriateness signal survives.

![Fig 3](figures/fig3_context.png)
*Figure 3. Context-conditional accuracy by axis, easy vs hard. Any value above the
0.500 line is sensitivity a scalar taste model cannot have.*

### 4.5 Taste as structured disagreement: personalisation beats consensus

The 10 annotators agree with each other only ~61% of the time. Treating that as
structure, we fit a **separate** taste vector per annotator and cross-test into a
10×10 matrix (Fig. 5). Applying your own taste (diagonal) reaches **0.763** —
above the crowd-agreement ceiling (0.732), because one person is more
self-consistent than the crowd — versus **0.606** for someone else's taste and
**0.675** for the pooled consensus (Fig. 4). Individual taste is real and
linearly learnable. Geometrically, ~48% of each person's taste lies on a shared
axis and ~52% is personal; two annotators are essentially orthogonal.

A companion result: **polarising looks are predictable.** For pairs judged by ≥3
annotators, the consensus-taste *margin* predicts whether the panel splits with
AUC 0.696, versus 0.508 from raw visual distance — controversy is
taste-structured, not mere similarity.

![Fig 4](figures/fig4_personas.png)
*Figure 4. Own taste > consensus > someone else's taste.*

![Fig 5](figures/fig5_cross_matrix.png)
*Figure 5. Cross-taste matrix: train on annotator i, test on annotator j. The
bright diagonal is personal taste.*

### 4.6 A mixture of tastes: a few latent personas

Full personalisation needs a model per person. We cluster the 10 taste vectors
into K personas and route each annotator to their persona's model. Three personas
reach **0.719** and four **0.724**, versus consensus 0.675 and personalised 0.763
— i.e. ~3 latent taste-types recover about half the personalisation gain with a
handful of models (Fig. 6). The clusters are stable with §4.5 geometry and are
partly interpretable: a *harmony/polish* mainstream (high correlation with visual
harmony, overall impression, craftsmanship) and an *idiosyncratic* minority whose
taste correlates with none of the named dimensions.

![Fig 6](figures/fig6_mixture.png)
*Figure 6. A few personas recover much of personalisation.*

---

## 5. Main results

**Table 1. What predicts human pairwise preference (Surrey, image-disjoint).**

| model | accuracy | what it isolates |
|---|---:|---|
| Chance (majority class) | 0.537 | — |
| VLM aesthetic dims (AesRec, 8) | 0.535 | explicit professional rubric |
| Photo confounds only | 0.573 | production value |
| Zero-shot style concepts (10) | 0.599 | nameable style directions |
| **Frozen FashionSigLIP critic** | **0.684** | tacit taste subspace |
| Human agreement (ceiling) | 0.732 | inter-annotator |

**Table 2. Context-conditional accuracy (scalar control = 0.500).**

| axis | easy (opposite pole) | hard (near neighbour) |
|---|---:|---:|
| formality | 0.924 | 0.633 |
| occasion | 0.901 | — |
| season | 0.790 | 0.649 |
| **overall** | **0.880** | **0.639** |

**Table 3. Taste is personal and low-K.**

| model | held-out acc |
|---|---:|
| cross-taste (someone else's) | 0.606 |
| consensus (1 model) | 0.675 |
| mixture, 3 personas | 0.719 |
| mixture, 4 personas | 0.724 |
| personalised (10 models) | 0.763 |

---

## 6. Discussion and limitations

**Taste is largely tacit.** The strongest taste signal we find is not nameable:
zero-shot concepts explain ~24%, an explicit VLM rubric does *worse* than the
confound floor, yet a linear read-out of the frozen encoder reaches 0.684. Named
aesthetic dimensions are only partly present in the representation and are not
what drives preference.

**Positioning vs VLM-scored aesthetics.** The prevailing "let a VLM score,
average experts" paradigm (e.g. AesRec) here *underperforms* a linear frozen
critic and, being a single scalar, is structurally blind to the context and
disagreement effects of §4.4–4.6.

**Honest negatives.** Fine-tuning the encoder for taste failed (we keep it
frozen); the VLM rubric underperforms; the hard context test shows much of the
easy 0.88 is recognition. We report these as results, not omissions.

**Limitations.** Surrey is small (1,064 looks), dated (2014 styling), and
confound-*poor* by construction, so the confound floor is clean here but does not
license the same claim on real runway imagery — a confound-controlled test there
is future work. There are only 10 annotators, so persona clusters are small and
their interpretable descriptions rely on 400 VLM-scored looks with weak
correlations. Rung-1 context pairs test appropriateness (partly recognition); the
harder aesthetic minimal pair (same look, break colour logic) needs controlled
image edits and expert labels.

---

## 7. Future work

- A confound-controlled minimal-pair benchmark on runway imagery (generate or
  source same-look/one-edit pairs; test whether taste survives with photo/brand
  fixed).
- Few-shot taste personalisation: soft-assign a new person to the persona mixture
  from a handful of their votes.
- A richer, supervised interpretability probe (per-image concept labels regressed
  onto features) to name more of the tacit subspace.
- Scaling the disagreement/persona analysis to a larger per-annotator dataset.

---

*Reproducibility.* Every number here is emitted by a script in `experiments/`
(`confound_baseline.py`, `frozen_critic.py`, `concept_probe.py`,
`build_context_benchmark.py`/`build_context_hard.py`/`eval_context.py`,
`taste_personas.py`, `taste_mixture.py`, `score_aesthetic_dims.py`/
`rich_concept_probe.py`) and stored in `experiments/out/*_results.json`; figures
by `make_figures.py`.
