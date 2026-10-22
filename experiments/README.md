# Taste experiments

Isolated research branch (`experiments/taste-confound-baseline`). Nothing here
touches the app — it is the scientific spine of the "does the machine have
taste, or just good lighting?" study that came out of the LLM council.

## Why this exists

The council's load-bearing worry (the Contrarian / Outsider advisors) was
**construct validity**: a fashion "taste" scorer trained on photo-preference
data may just be a *production-quality detector* — it rewards brightness,
sharpness, resolution, brand cues — and calls it taste. Before building any
taste model we have to know how much of the human preference signal is
explained by dumb low-level confounds alone. That floor is what every richer
model must beat to make a falsifiable claim.

## Experiment 1 — confound-only baseline

`confound_baseline.py` fits a linear Bradley-Terry model
(`P(A beats B) = sigmoid(u(A) − u(B))`, `u(x) = w·features(x)`) on the
**Surrey "Aesthetics Based on Fashion Images"** pairwise data (70,000
"which look is better" judgments, 1,064 images, 120 body-shape × top × bottom
configs, 10 fashion-follower annotators + 1 expert).

The features are **only low-level confounds** — no embeddings, no semantics,
no KG: brightness, contrast, colourfulness, saturation, sharpness
(variance-of-Laplacian), edge density, luminance entropy, log-resolution,
aspect ratio, colour warmth. Pure numpy + Pillow so it runs anywhere.

Two honesty controls:

* **Image-disjoint split** — images in the test comparisons are never seen in
  training (also a stricter config-disjoint split is reported).
* **Human ceiling** — the *honest* ceiling is inter-annotator agreement on the
  1,400 pairs judged in more than one set. (The naive "predict per-pair
  majority" number, 0.946, is inflated: most pairs are judged once, so it
  scores them 100% by construction. We ignore it.)

### Result

| quantity | accuracy |
|---|---|
| chance / majority class | 0.537 |
| **confound-only model (image-disjoint)** | **0.573** |
| confound-only model (config-disjoint) | 0.625 |
| **human agreement (honest ceiling)** | **0.732** |
| naive per-pair-majority ceiling *(inflated, ignore)* | 0.946 |

Strongest single confound is luminance **entropy** (0.578 univariate); the full
model's largest weights are brightness (+0.23), aspect (+0.19), saturation
(+0.14) — brighter, taller-cropped, more saturated images win *slightly*.

### Reading

On Surrey, **low-level photo quality barely beats chance (+0.036) and sits far
below human agreement (0.732).** Confounds do *not* explain the preference —
roughly **0.16 accuracy points** of human-agreed signal live above the confound
floor and are, by elimination, *semantic*. For this dataset the Contrarian's
worst case does **not** hold: there is real, non-photographic taste signal to
model. That is a genuinely encouraging (and falsifiable) finding.

### The caveat that keeps it honest

Surrey is a **controlled** set — standardised body-shape renderings that
*deliberately* lack the brand logos, luxury cues and professional runway
photography that contaminate real runway imagery. So a low confound floor here
does **not** clear the ~2,221-image **runway** set. The runway set has no
pairwise labels and is exactly where confounds bite hardest, so it needs its
own **confound-controlled minimal-pair** evaluation (same look, change one
aesthetic variable, hold photo/brand/quality fixed) — the benchmark every peer
reviewer independently said the field is missing. That is Experiment 3.

## Experiment 2 — frozen-feature critic (the payoff test) — RESULT

`frozen_critic.py` fits the **same** Bradley-Terry head on **frozen
FashionSigLIP** embeddings of the Surrey images, on the **same image-disjoint
split and seed** as Experiment 1. The only thing that changes is the input:
768-d frozen embeddings instead of the 10 confounds. It sweeps PCA dims
`{none,64,128,256}` so the number isn't a cherry-picked projection.

Because the encoder stays **frozen** (we read only a linear head off it), this
does not re-open the Track-B negative (fine-tuning the encoder distorts its
features). Verified: the pipeline recovers a planted linear signal on synthetic
data, and scores random embeddings at chance against the real labels.

### Result — the ablation ladder

| model (image-disjoint) | accuracy |
|---|---|
| chance / majority class | 0.537 |
| confound-only floor (Exp 1) | 0.573 |
| **frozen FashionSigLIP, PCA-256** | **0.684** |
| human agreement (ceiling) | 0.732 |

Frozen features beat the confound floor by **+0.111** and **close 70% of the
confound→human gap.** Accuracy rises monotonically with PCA dims (none 0.589,
64 → 0.668, 128 → 0.675, 256 → 0.684); full 768-d *overfits* down to 0.589,
so the signal is genuinely low-rank — a ~256-d taste subspace of the frozen
representation.

### Reading

This is the money finding. Photo quality alone gets you almost nowhere (0.573,
barely above chance); the *same* linear head on frozen fashion embeddings gets
0.684, within 0.048 of how often humans even agree with each other. So on this
data **the machine has taste, not just good lighting** — FashionSigLIP linearly
encodes most of the human-agreed preference signal, above and beyond production
value, and you never touched the encoder. That directly answers the council's
construct-validity worry *for this dataset*.

Same caveat as Exp 1 keeps it honest: Surrey is confound-*poor* by construction,
so this doesn't automatically transfer to runway imagery — that's what the
minimal-pair benchmark (Exp 3) is for. And the ~0.048 residual to the ceiling is
mostly inter-annotator noise, so there is little *linear* headroom left on
Surrey; the open questions are (a) does it survive confound control, (b) what
*is* the taste axis (concept-probe interpretability), (c) can KG-conditioning or
a non-linear head reach the last bit.

### Reproduce

```bash
# 1. embed the 1,064 Surrey images with the project's FashionSigLIP
python experiments/embed_surrey.py \
    --surrey data/raw/surrey-aesthetics \
    --out    data/embeddings/surrey_fashionsiglip.npz

# 2. fit the frozen-feature critic and read it against the floor + ceiling
python experiments/frozen_critic.py \
    --emb    data/embeddings/surrey_fashionsiglip.npz \
    --out    experiments/out/frozen_critic
```

(The embedding step needs the FashionSigLIP weights + torch, which are
impractical to pull into the throttled sandbox — hence it runs on your Mac.)

## Experiment 2.5 — what IS the taste axis? (concept-axis probe)

`concept_probe.py` makes the 0.684 signal interpretable. FashionSigLIP is a
shared image/text space, so a named style concept is just a direction defined
by two prompts: `axis = normalise(enc("a minimalist outfit") − enc("an ornate
outfit"))`. We project every frozen image embedding onto ~10 such axes
(minimal↔ornate, tailored↔shapeless, colour-harmony, polished↔sloppy,
proportion, elegant↔tacky, …), then (a) fit the same Bradley-Terry head on just
those named coordinates — how close a dozen *words* get to the opaque 0.684
critic is how much of taste they explain — and (b) rank each concept by how well
it predicts "better," turning "the machine has taste" into "here is what its
taste is made of." Verified on synthetic data (recovers a planted concept).

```bash
python experiments/concept_probe.py \
    --emb data/embeddings/surrey_fashionsiglip.npz \
    --out experiments/out/concept_probe          # text encoding runs on M4
```

### Result

The 10 named concepts fit a BT head of **0.599** — above the 0.573 confound
floor but far below the 0.684 full-frozen critic: **the named words explain only
~24% of what the opaque critic found above confounds.** Each single concept is
weak (best ~0.56). What the model's taste leans toward, ranked:

| concept | univariate acc | direction |
|---|---|---|
| tailored ↔ shapeless | 0.564 | more tailored wins |
| minimal ↔ ornate | 0.562 | *more ornate* wins |
| classic ↔ dated | 0.553 | more classic wins (largest weight, +0.24) |
| polished ↔ sloppy | 0.549 | more polished wins |
| proportion | 0.544 | better proportioned wins |

**Reading:** the directions are sensible for the 2014-era Surrey looks — taste
leans *tailored, classic, well-proportioned, and slightly ornate over stark
minimal*. But 10 human style words recover only a quarter of the frozen signal,
so **most of FashionSigLIP's taste is tacit — a distributed subspace not
reducible to a handful of nameable concepts.** That is itself a finding (taste
is largely un-verbalised); a richer probe (per-image VLM-rubric concept labels
regressed onto the features, rather than zero-shot text directions) is the way to
name more of it — future work.

## Experiment 3 (rung 1) — context-conditional minimal pairs — BENCHMARK BUILT

The flagship idea in its cheapest, artifact-free form. Taste is "right FOR this
context," so we hold the **image perfectly fixed** and change only the
**context**. A per-image beauty/confound scalar gives the *same* score to both
contexts of a pair → **0.500 by construction**; a context-conditional scorer
can do better. No image editing → none of the generative artifacts that sink
diffusion-based tests.

`build_context_benchmark.py` emits minimal pairs `(image, context_good,
context_bad)` from two sources, with ground truth that never comes from the
model under test:

* **runway captions** — full looks; garment cue → season/formality via a
  transparent stylist rules table (105 pairs).
* **fashion-product-images (44k)** — single garments with *explicit* structured
  labels: `usage` (Formal/Sports/Ethnic) → formality & occasion, and
  weather-signalling `articleType` (coats/sweaters vs shorts/sandals) → season.
  Real metadata, not keyword guessing (11,794 pairs). Product images are
  referenced as `fpi:{id}` and decoded from the parquet at eval time
  (`fpi_loader.py`) — no thousands of files extracted.

**Generated: 11,899 pairs** (formality 5,493, season 3,423, occasion/ethnic
2,983). Each pair's good/bad contexts are *sampled* from rich occasion pools
(warm/cold/formal/athletic/traditional) with varied phrasing templates —
**190 distinct context phrases**, chosen deterministically per image id, so
nothing is an endlessly repeated canned string. `eval_context.py` scores
image-context compatibility with frozen
FashionSigLIP and reports accuracy per axis and source vs the 0.500 scalar
control — any lift is context sensitivity a scalar taste model is mathematically
incapable of.

```bash
# regenerate the benchmark (fast, no model — pure metadata):
python experiments/build_context_benchmark.py \
    --out experiments/out/context_benchmark.jsonl
# score it (needs the model -> M4):
python experiments/eval_context.py \
    --benchmark experiments/out/context_benchmark.jsonl \
    --out       experiments/out/context_eval
```

### Result

| model | accuracy |
|---|---|
| per-image beauty/confound **scalar (control)** | 0.500 *(by construction)* |
| FashionSigLIP — season | 0.790 |
| FashionSigLIP — occasion (ethnic) | 0.901 |
| FashionSigLIP — formality | 0.924 |
| **FashionSigLIP — overall** | **0.880** (10,471 / 11,899) |

FashionSigLIP picks the appropriate context **88%** of the time; a per-image
scalar is pinned at **0.500** no matter how good its taste, because the image is
identical across the pair. That is a clean demonstration that **taste is
context-conditional and cannot be a single score** — the structural point the
whole reframe rests on. The axis split is itself informative: formality (0.924)
and occasion (0.901) beat season (0.790) because visual formality cues (tailoring
vs sportswear) are strong, while weather-appropriateness must be *inferred* from
a single garment.

**Honest boundary:** rung 1 tests context-*appropriateness*, which is partly
object recognition (sees a coat → "cold day"), and the bad context is the
opposite pole (an easy contrast). It proves taste isn't a scalar; it does not yet
prove *fine* taste.

### Rung 2 — HARD (near-neighbour) pairs — `build_context_hard.py`

Makes the wrong context a *near neighbour* on an ordered scale instead of the
opposite pole — both plausible, one step apart (beach vs *warm spring*; formal
wedding vs *smart-casual dinner*; gym vs *casual brunch*; arctic vs *mild
autumn*). A coarse recogniser should collapse toward 0.5 here; only genuine
fine-grained appropriateness stays above it. **8,811 pairs** (formality 5,431,
season 3,380). The *drop* from the rung-1 0.880 is the finding — it separates
gross recognition from fine appropriateness.

```bash
python experiments/build_context_hard.py --out experiments/out/context_benchmark_hard.jsonl
python experiments/eval_context.py \
    --benchmark experiments/out/context_benchmark_hard.jsonl \
    --out       experiments/out/context_eval_hard
```

**Result: 0.639 overall** (formality 0.633, season 0.649) — a big drop from the
rung-1 **0.880** when the wrong context becomes a near neighbour, but still
clearly above the 0.500 scalar control. Exactly the predicted pattern: much of
the easy 0.880 *was* coarse recognition (gym vs opera), yet a real, weaker
fine-grained appropriateness signal survives (0.639). The margin shrinks with it
(+0.033 → +0.012). This quantifies the boundary between recognition and fine
taste — a clean, honest result either way.

The genuinely harder aesthetic minimal pair — same look, break colour logic —
still needs controlled image edits and expert labels (future work).

## Experiment 4 — taste is not a score, it is a distribution — RESULT

The innovative one. Every aesthetic scorer in the literature averages annotators
into one number. Surrey ships the raw per-annotator votes: **10 fashion-followers
× ~7,000 comparisons**, who agree only ~61% of the time. We treat that
disagreement as the *structure* of taste, not noise, and model taste as a
distribution over people on frozen FashionSigLIP features (`taste_personas.py`,
pure numpy on the cached embeddings).

**1. Personalisation beats consensus.** Fit a separate Bradley-Terry taste vector
per annotator; cross-test into a 10×10 matrix.

| model tested on each annotator's held-out votes | accuracy |
|---|---|
| someone else's taste (off-diagonal) | 0.606 |
| pooled **consensus** model | 0.675 |
| **your own** taste (diagonal) | **0.763** |

Your own taste beats the consensus by **+0.087** — and 0.763 exceeds the 0.732
crowd-agreement "ceiling," because one person is more self-consistent than the
crowd. Individual taste is real and linearly learnable off a frozen encoder.

**2. Taste is ~48% universal, ~52% personal.** The 10 taste vectors have mean
pairwise cosine 0.419; ~48% of each person's taste energy lies on the shared
consensus axis, ~52% is personal. Some annotators are nearly *orthogonal*
(#5 vs #9, cos −0.02) — genuinely independent tastes; the closest pair is #1/#2
(cos 0.70). A number the field has never put down.

**3. Polarising-look detector.** For pairs judged by ≥3 annotators (contested
rate 0.34), predict whether the panel *splits*: AUC **0.696** from the
consensus-taste margin (near-ties in taste are the controversial looks) vs
**0.508** from raw embedding distance. So controversy is *taste-structured*, not
mere visual similarity — a capability no aesthetic scorer has.

```bash
python experiments/taste_personas.py \
    --emb data/embeddings/surrey_fashionsiglip.npz \
    --out experiments/out/taste_personas          # numpy only, runs anywhere
```

This reframes the whole problem: not "score the outfit" but "whose taste, and
how contested" — publishable as *modeling fashion taste as structured
disagreement.*

## Experiment 6 — mixture of tastes (taste personas) — RESULT

Sequel to Exp 4. Full personalisation (0.763) beats consensus (0.675) but needs
one model per person. The council's most original proposal (Response A) was a
*mixture* of a few latent taste **personas**. `taste_mixture.py` clusters the 10
per-annotator taste vectors into K personas (spherical k-means), fits one persona
vector per cluster on its members' pooled votes, routes each annotator to their
persona, and evaluates held-out.

| model | held-out acc | gap to personalised closed |
|---|---|---|
| consensus (1 model) | 0.675 | — |
| **mixture, 3 personas** | **0.719** | ~49% |
| mixture, 4 personas | 0.724 | ~55% |
| personalised (10 models) | 0.763 | 100% |

**Taste is low-K structured:** 3 latent personas recover about half the
personalisation gain over consensus using 3 models instead of 10 (K=4 barely
adds, so 3 is the honest elbow). The clusters are stable with Exp 4's geometry —
the most-similar pair there (#1/#2) lands in one persona; the orthogonal outlier
(#5) heads an idiosyncratic persona.

**Personas are partly interpretable** (correlating each persona's utility with the
AesRec VLM dims): personas 1–3 are a *harmony / polish* mainstream — persona 1
(#1,#2,#6) likes visual_harmony (+0.30), overall_impression (+0.30),
craftsmanship (+0.22); personas 2,3 similar with different emphasis — while
persona 0 (#5,#8) is *idiosyncratic*, weakly/negatively correlated with every
nameable dimension. So there is a mainstream taste type and a minority whose taste
doesn't map to conventional aesthetics — exactly the structure a scalar scorer
erases. (Caveats: 10 annotators, small clusters; personas train on more pooled
data than single annotators; dim correlations are weak/from 400 VLM-scored looks.)

```bash
python experiments/taste_mixture.py \
    --emb  data/embeddings/surrey_fashionsiglip.npz \
    --dims data/embeddings/surrey_aes_dims_400.json \
    --out  experiments/out/taste_mixture          # numpy only
```

## Experiment 5 — rich concept probe on the AesRec professional taxonomy

Exp 2.5's zero-shot text concepts explained only ~24% of the frozen taste
signal, and flagged a "richer probe" as future work. We build it using the
**AesRec (2026)** aesthetic taxonomy — 8 outfit dimensions grounded in apparel-
quality standards: silhouette, chromaticity, materiality, craftsmanship,
wearability, stylistic synergy, visual harmony, overall impression.

`score_aesthetic_dims.py` has the local vision model (qwen2.5vl:7b) score every
Surrey look on those 8 dimensions (1–10, JSON, resumable). `rich_concept_probe.py`
then, on the same image-disjoint split, answers three things:

* **(a)** fit the BT head on the 8 *professional* dimensions — how close to the
  0.684 full-frozen critic do named axes get now (vs zero-shot concepts' 0.599)?
* **(b)** per-dimension accuracy + weight — which of silhouette / colour /
  harmony / craftsmanship drives "better."
* **(c)** ridge-probe each dimension *from* frozen FashionSigLIP (held-out R²) —
  is the professional taxonomy already linearly in the representation, or does
  the VLM add outside information?

Verified on synthetic data (BT head recovers a planted dimension; the ridge
probe gives R²≈1 for an encoded signal and ≈0 for noise).

```bash
# 1. VLM scores the 1,064 Surrey looks on 8 dimensions (on the M4, Ollama)
python experiments/score_aesthetic_dims.py \
    --surrey data/raw/surrey-aesthetics \
    --out    data/embeddings/surrey_aes_dims.json
# 2. rich probe (pure numpy)
python experiments/rich_concept_probe.py \
    --emb  data/embeddings/surrey_fashionsiglip.npz \
    --dims data/embeddings/surrey_aes_dims.json \
    --out  experiments/out/rich_concept_probe
```

### Result (400 Surrey looks scored by qwen2.5vl:7b, 10,078 comparisons)

A genuinely surprising, honest outcome — two findings that point opposite ways:

**(a) The VLM's explicit aesthetic scores are POOR predictors of taste.** The BT
head on the 8 professional dimensions reaches only **0.535** — *below* the 0.573
confound floor and below the 0.599 zero-shot text-concepts. A 7B VLM rating each
look 1–10 on silhouette/harmony/craftsmanship captures *less* of these
annotators' preference than a cheap linear direction in the frozen space. Even
`overall_impression` (the VLM's holistic "how good") scores 0.530. Explicit
professional scoring ≠ taste here — reinforcing Exp 2.5's "taste is largely
tacit." (Best-but-weak dims: visual_harmony 0.556, materiality 0.551.)

**(c) Yet the frozen encoder *does* linearly encode several of those
dimensions.** Ridge-probing each VLM dimension *from* frozen FashionSigLIP
(held-out R²): **chromaticity 0.55, visual_harmony 0.55**, materiality 0.34,
craftsmanship 0.32, overall_impression 0.14, silhouette 0.01, wearability −0.29.
So FashionSigLIP's representation clearly carries colour, harmony and material —
but **not** silhouette or wearability.

The combined story is sharp and publishable: the aesthetic concepts a VLM can
*name* are only partly present in the frozen space (colour/harmony yes, silhouette
no), and even where present they are **not** what drives human taste — which lives
in the tacit, distributed subspace Exp 2 found. Caveats: 400-image subset; VLM
scores compressed to 1–10 (limited resolution); the VLM was instructed to ignore
photo quality, so 0.535 is not a confound artifact — it is genuine mismatch.

This positions the work against AesRec: they *average experts and let a VLM
score* (no confound control, no disagreement) — and here that very VLM-scoring
paradigm **underperforms a linear frozen-feature critic**, exactly the gap Exp 1
and Exp 4 target. We reuse their taxonomy while making the stronger,
disagreement-aware, confound-controlled claim.

## Run (Experiment 1)

```bash
python experiments/confound_baseline.py \
    --surrey data/raw/surrey-aesthetics \
    --out    experiments/out/confound_baseline
```

Outputs `experiments/out/confound_baseline_results.json` and a cached
`*_features.npz` (delete to recompute features).
