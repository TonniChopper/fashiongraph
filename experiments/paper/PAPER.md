# The Frozen Eye
### A frozen fashion encoder is blind to relational meaning and to taste — a knowledge-graph system that restores the first, and a confound-controlled study that dissects the second

**Paper draft (~8 pages, expanded).** Taste-first structure per the council verdict
(`PAPER_OUTLINE.md`); the fuller thesis version is `THESIS_DRAFT.md`. Every number in
§4–§8 is produced by a script in `experiments/` with results in
`experiments/out/*_results.json`; figures by `make_figures.py`; sources in `SOURCES.md`.

---

## Abstract

A modern fashion encoder is a superb *perceiver* of surfaces, and the field has taken
the next step on faith: score an outfit's "aesthetics" on a single learned scale trained
on averaged human ratings. We argue that scalar aesthetic score is the wrong object, and
we show it. Using a **frozen** FashionSigLIP encoder and the Surrey pairwise dataset
(1,064 looks, ~70k "which looks better" judgments from 10 annotators), we find: (i)
low-level photo **confounds barely beat chance** (0.573 vs 0.537, human agreement 0.732),
so preference is semantic, not production value; (ii) a linear head on the frozen encoder
recovers most of the human-agreement signal (0.684) but it is **low-rank and largely
tacit** — zero-shot style concepts explain ~24%, and an explicit VLM aesthetic rubric
does *worse* than the confound floor; (iii) taste is **context-conditional** — on minimal
pairs that hold the image fixed and change only the occasion, a per-image scalar is
**0.500 by construction** while the encoder reaches 0.88; (iv) taste is **structured
disagreement** — modelling the raw per-annotator votes, personalisation beats consensus
(0.763 vs 0.675) and a few latent **personas** recover half that gain; polarising looks
are themselves predictable. Several results are honest negatives. The taste study is one
half of a larger argument. Its other half is **FashionGraph**, a knowledge-graph-native
multimodal system that grounds the *same* frozen encoder in a symbolic fashion graph —
visual "mirror-node" prototypes and image→graph matching against labelled runway
collections — and, with **no training**, reads an outfit's designer lineage at **~4.6×
chance** (cross-collection top-1 ≈ 0.41). Around this grounding it composes a VLM
look-reviewer, retrieval, a self-growing agent, and an infinite-canvas interface, and the
taste findings feed back as a persona-aware, context-conditional stylist. The throughline
unifies both halves: a frozen eye is blind to **relational meaning** and to **taste**, and
both gaps close through **scaffolding — a graph for structure, personas and context for
taste — not retraining**.

---

## 1. Introduction

Ask a stylist whether an outfit is good and they will not give you a number. They will
say *"great idea, wrong shoes,"* or *"breaks the rule but pulls it off."* Taste is not a
point on a beauty axis; it is a judgment about **what** the look is for and **whose** eye
is judging. Yet the dominant way to make a machine "have taste" is to regress a single
aesthetic score against averaged human ratings — and to trust it.

There is an obvious reason to distrust it. On photographs, an aesthetic score is easily
confounded with brightness, sharpness, resolution, and production polish, so a model that
appears to rank *taste* may in fact be ranking *photography*. Before we credit a model
with taste at all, its signal has to survive separation from these confounds. That is the
question this paper opens with — *does the machine have taste, or just good lighting?* —
and the answer reshapes the object of study.

We adopt a deliberately austere setup. The encoder stays **frozen** throughout — an
earlier attempt to fine-tune it for taste failed, consistent with known feature
distortion under small data — and we only ever fit a linear Bradley-Terry head, on an
**image-disjoint** split, against an honestly-computed human-agreement ceiling. The
austerity is the point: every result below is a statement about what is *already present*
in a pretrained representation, not about what a large enough training run could memorise.
Under these constraints, four findings emerge, each retiring a piece of the scalar
picture:

1. **Photo quality is not taste.** Low-level confounds barely clear chance; the
   human-agreed signal on Surrey is semantic.
2. **The taste a frozen encoder holds is low-rank and mostly tacit.** A linear read-out
   reaches 0.684, but named style concepts and an explicit professional VLM rubric capture
   little of it — the rubric does *worse* than the confounds.
3. **Taste is context-conditional.** On minimal pairs that change only the occasion, a
   per-image scalar is *provably* at 0.5 while the encoder reaches 0.88 — taste is not a
   number attached to an image.
4. **Taste is structured disagreement.** The 10 annotators agree only ~61% with each
   other; treating that as structure rather than noise, individual taste is learnable
   (personalisation beats consensus), low-dimensional in a few **personas**, and even
   *controversy* — which looks will split a panel — is predictable.

These are not four disconnected results. They are the shape of what a frozen encoder
*cannot* do alone in one dimension — the aesthetic one — and the fix is external
structure, not more training: a **context** to be right for, a **person** to have taste
for.

The frozen eye is blind in a second dimension too, and this is where the study meets a
built system. A FashionSigLIP encoder can tell a beige coat from a black one flawlessly,
yet it cannot say *whose* coat it is, *what* it belongs with, or *where its lineage runs*
— relational knowledge that lives in a graph, not in pixels. Fashion knowledge graphs,
meanwhile, are almost always purely symbolic: they know that Bottega and Margiela are
connected but cannot look at an image. **FashionGraph** joins the two. Every
designer/aesthetic node carries a visual **mirror-node** prototype, and an outfit photo is
matched image-to-image against ~2,200 labelled runway looks across 11 houses before the
symbolic graph is traversed for lineage — turning *"reads minimalist"* into *"nearest to
Marni FW-26 and Rick Owens; lineage traces to Margiela."* With **zero training**, this
grounding recognises the designer of an unseen look at **top-1 ≈ 0.41, ~4.6× chance**, on
a split that holds out entire collections. Around that core, FashionGraph is a working
creative-director system — a router over three modes (personal stylist, indie brand
bootstrapper, B2B trend intelligence), a VLM look-reviewer, KG-fused retrieval, a
LoRA-adapted domain LLM, an autonomous ReAct agent that grows its own graph from what it
reads, and a bespoke infinite-canvas interface the model works *on*. The taste findings
close the loop, turning the stylist persona-aware and context-conditional and giving it a
detector for looks that will divide an audience.

Both halves make the same point. A frozen eye is blind to **relational meaning** and to
**taste**; **scaffolding — a graph for structure, personas and context for taste — is what
restores sight, without retraining the eye.**

**Contributions.** (1) **FashionGraph**, a knowledge-graph-native multimodal fashion
system whose visual mirror-node grounding recognises designers zero-shot at ~4.6× chance
(§8). (2) A confound-controlled analysis showing a frozen fashion encoder carries a real
but low-rank, largely tacit taste signal (§4–§5). (3) A released **context-conditional
minimal-pair benchmark** and the demonstration that taste cannot be a scalar (§6). (4) A
model of **taste as structured disagreement** — personalisation, personas, and a
polarising-look detector (§7). Several results are reported as honest negatives.

---

## 2. Related work

**General computational aesthetics.** The canonical datasets — AVA (~250k images with
1–10 crowd ratings) and AADB (~10k images with eleven interpretable attributes) — frame
aesthetics as a per-image score, optionally decomposed into named attributes such as
colour harmony, symmetry and rule-of-thirds. This literature is the origin of the scalar
habit we push against. It is also general-domain: its images are photographs judged as
*photographs*, so the very production-value cues we treat as confounds are, there, part of
the target. Our contribution is orthogonal — we ask what survives once those cues are
partialled out, and we do it on *fashion* looks, where "good" is about the garment and its
context rather than the photograph.

**Personalised aesthetics.** PARA and FLICKR-AES model per-user aesthetic preference on
general images and establish that aesthetic judgment decomposes into a shared component
and a personal one. We inherit that intuition and sharpen it. Where personalised-aesthetics
work typically predicts a *rating* per user and reports mean error, we model *pairwise*
fashion taste per annotator, quantify the shared-versus-personal split directly (≈48%/52%,
§7), and go further than personalisation to a *mixture* of a few latent personas — a
structure those datasets, with their thousands of thinly-overlapping raters, cannot
estimate but Surrey's ten densely-overlapping annotators can.

**Fashion pairwise aesthetics.** Surrey (Gaur & Mikolajczyk, 2014) remains, to our
knowledge, the only public dataset that combines fashion imagery, *pairwise* "which looks
better" judgments, and *per-annotator* votes. Its scale and age are real limitations
(§9), but its structure is exactly what a study of disagreement requires and what larger,
newer sets lack: ten identifiable judges, each with thousands of comparisons and
substantial pair overlap. Our entire §7 is only possible because those raw votes were
never averaged away.

**VLM-scored aesthetics.** The most recent line — exemplified by AesRec (2026), which
scores outfits on eight professional dimensions with a vision-language model and validates
against an averaged expert panel — represents the "average the panel, let a VLM score"
paradigm. It controls for no confounds and models no disagreement, and it treats the VLM's
verdict as ground truth. We use it as both foil and tool: §5 adopts AesRec's eight-dimension
taxonomy as an interpretable probe, and finds that the VLM's explicit scores are a *worse*
predictor of human pairwise taste than a linear read-out of the frozen encoder — a direct,
quantitative argument against that paradigm.

**Frozen versus fine-tuned features.** Kumar et al. (2022) show that full fine-tuning of a
pretrained encoder can distort its features and hurt out-of-distribution performance,
especially under limited data. Our own attempt to fine-tune FashionSigLIP for taste
reproduced exactly this failure (the encoder collapsed on held-out collections), which is
why the frozen-encoder-plus-linear-head protocol is not a convenience but a principled
choice: it isolates the pretrained representation and makes every number a property of
that representation rather than of an over-fit adapter.

**KG-native multimodal fashion.** Fashion knowledge graphs are typically built by
Farfetch-style NER and entity linking over product text — symbolic, and blind to images.
Fashion vision models (FashionCLIP, FashionKLIP, Marqo-FashionSigLIP) are the opposite:
strong shared image–text embeddings with no relational memory. FashionGraph joins them by
attaching a visual prototype to each symbolic node and matching photographs against real
collections before traversing relations — the design we detail in §8.

**The KG4MM ↔ MM4KG duality.** Multimodal knowledge graphs are usually cast in one of two
directions: knowledge *helping* multimodal tasks (KG4MM — e.g. retrieval-augmented VQA, or
relation-graph attention with cross-modal alignment as in MR-MKG), or multimodal signals
*helping* build and complete graphs (MM4KG — e.g. annotation-free MMKG construction from
images, and graph-augmented retrieval as in MMGraphRAG). FashionGraph is deliberately
*both*: the graph grounds the stylist (KG4MM), and a vision-language model reads runway
imagery to write image-grounded edges back into the graph (MM4KG). This bidirectional use,
applied to fashion reasoning and stylist grounding rather than encyclopaedic QA, is the
underexplored slot our system occupies.

---

## 3. Setup

**Data.** Surrey comprises 1,064 rendered full-body looks arranged in 120 configurations —
a factorial cross of body shape, top garment and bottom garment — together with ~70,000
pairwise "which looks better" judgments collected from ten fashion-following annotators.
Because it is a *controlled* set, it is confound-**poor** by construction: the images vary
the garment and body while holding much of the photographic context fixed. That property
is a double-edged sword we return to in §9 — it is precisely what lets us isolate a clean
confound floor, and precisely why the floor does not transfer unaltered to real runway
photography.

**Encoder and head.** We use Marqo-FashionSigLIP, a fashion-tuned SigLIP model with a
shared image–text space, entirely **frozen**. We cache its 768-dimensional image
embeddings once and fit only a linear Bradley-Terry utility, `u(x) = w·φ(x)` with
`P(A ≻ B) = σ(u(A) − u(B))`. This is the minimal model that turns a representation into a
ranking; any accuracy it achieves is a lower bound on the information the frozen features
contain about human preference.

**Protocol.** All accuracies are pairwise on an **image-disjoint** split — no image in a
test pair is ever seen at training time — under a fixed seed, so a model cannot succeed by
memorising an image's average outcome. Estimating the human ceiling requires care: because
most Surrey pairs are judged only once, a "predict the per-pair majority" oracle scores
0.946, but that number is inflated by the single-judgment pairs it trivially fits. The
honest ceiling is **inter-annotator agreement on the multiply-judged pairs, 0.732** — how
often two humans even agree — and it is the bar we read every model against. Chance, the
majority-class rate, is 0.537.

---

## 4. How much taste lives in a frozen encoder?

We first ask whether Surrey preference is explained by production value alone. We fit the
Bradley-Terry head on a vector of **low-level confounds only** — mean brightness, contrast,
Hasler–Süsstrunk colourfulness, saturation, variance-of-Laplacian sharpness, edge density,
luminance entropy, log-resolution, aspect ratio and colour warmth — with no semantic
features whatsoever. This model reaches **0.573**, a mere 3.6 points above the 0.537 chance
rate and far below the 0.732 human ceiling (Fig. 1, Table 2). Its strongest single cue is
luminance entropy, and its largest weights favour brighter, taller-cropped, more saturated
images — a mild "flattering photo" preference, and nothing more. The reading is
unambiguous: on Surrey, low-level photography does *not* explain which look wins. The
human-agreed signal is **semantic**.

We then swap the input for the frozen encoder and change nothing else. The same linear
head on FashionSigLIP reaches **0.684**, closing roughly 70% of the gap between the
confound floor and human agreement, with the encoder never touched. Two properties of this
number matter. First, it is a *lower bound* obtained by a linear probe; the representation
plausibly holds more taste than a hyperplane can extract. Second, the signal is
**low-rank**. Sweeping the probe's input dimensionality, accuracy rises from 0.589 at full
768-d to 0.668, 0.675 and **0.684** at PCA-64, -128 and -256 — and the *full*-dimensional
model is the *worst* (Fig. 2). A representation whose taste signal improves as dimensions
are removed is telling us the signal occupies a compact subspace and the remaining
directions are, for this task, noise the linear model overfits. This low-rank structure is
what later lets a handful of personas (§7) and a small set of concept axes (§5) engage the
signal at all.

Finally, the frozen protocol is not merely convenient. We attempted to fine-tune the
encoder for taste and it failed in the manner Kumar et al. (2022) predict — the adapted
model collapsed on held-out collections while improving on the training distribution. We
therefore report this as an **honest negative** and keep the encoder frozen: the taste that
follows is taste the pretrained model already had, not taste an adapter memorised.

![Fig 1](figures/fig1_ladder.png)
*Figure 1. What predicts human preference (image-disjoint). Low-level confounds and an
explicit VLM aesthetic rubric barely clear chance; a linear read-out of frozen
FashionSigLIP reaches 0.684, most of the way to human agreement (0.732).*

![Fig 2](figures/fig2_pca_sweep.png)
*Figure 2. The taste signal is low-rank: accuracy peaks at PCA-256 (0.684) and degrades at
full 768-d (0.589), so removing dimensions helps.*

---

## 5. What is legible? Taste is largely tacit

A frozen encoder holds taste; can we *name* it? We probe the 0.684 signal two ways, both
on the same image-disjoint split.

**Zero-shot style concepts.** Because FashionSigLIP shares an image–text space, a named
style is simply a direction: for each of ten bipolar concepts (minimal↔ornate,
tailored↔shapeless, colour-harmony, polished↔sloppy, proportion, and so on) we take the
difference of the two prompts' text embeddings as an axis and project every image onto it.
A Bradley-Terry head on these ten interpretable coordinates reaches **0.599** — above the
confound floor, but explaining only about **24%** of the frozen signal above that floor.
Each single concept is weak (the best, tailored-versus-shapeless, reaches 0.564), and the
directions the model prefers are sensible for 2014-era looks: more tailored, more classic,
better proportioned, and — revealingly — *more ornate over stark minimal*. Ten words
recover a quarter of the taste.

**A professional VLM rubric.** We then replace hand-picked concepts with AesRec's eight
outfit dimensions (silhouette, chromaticity, materiality, craftsmanship, wearability,
stylistic synergy, visual harmony, overall impression) and have a 7B vision-language model
score each look 1–10 on all eight, with an explicit instruction to ignore photographic
quality. A head fit on these eight *professional, model-produced* scores reaches only
**0.535** — *below* the confound floor, and below the zero-shot concepts. The VLM's own
holistic `overall_impression` scores 0.530. An explicit rubric, produced by a capable
vision-language model, is a **worse** taste predictor than a cheap linear direction in the
frozen space.

Why should an explicit rubric underperform? Three mechanisms are plausible, and they have
architectural consequences. First, **quantisation**: compressing a look to eight integers
in 1–10 discards the fine, continuous differences that pairwise taste is made of — two
looks a stylist ranks confidently may receive identical rounded scores, so the head sees
ties where humans see a winner. Second, **prior mismatch**: a general VLM applies an
internet-averaged aesthetic prior, whereas Surrey taste is idiosyncratic and half-personal
(§7); the VLM is answering "is this conventionally good?" while the annotators answer "do
*I* prefer this?" Third, **entanglement and instruction leakage**: the eight dimensions are
not independent and the VLM cannot fully suppress the production cues we asked it to ignore,
so its "aesthetics" partly re-encode the very confounds §4 shows are uninformative here. The
implication for future systems is concrete: routing taste through a natural-language rubric
is a lossy bottleneck. A faithful taste model should read the *continuous* representation
directly, or model per-rater structure, rather than distil taste into a handful of named
scalars a language model narrates.

**What the encoder does and does not encode.** The rubric's failure is not the whole story.
We ask, separately, whether each of the eight dimensions is even *present* in the frozen
features by ridge-regressing the VLM's per-dimension scores onto the embeddings and reading
held-out R². The answer is sharply uneven (Fig. 7): **chromaticity (0.55)** and **visual
harmony (0.55)** are strongly linearly decodable, materiality (0.34) and craftsmanship
(0.32) moderately, but **silhouette (0.01)** and **wearability (−0.29)** are essentially
absent. FashionSigLIP was trained by contrastive image–text retrieval, whose captions are
dominated by colour, material and category words; it therefore encodes global appearance
statistics — colour, texture, overall palette — but *not* three-dimensional garment
structure, cut, fit or proportion, which require geometric and pose reasoning that
image–text contrast never supplies. This is the deepest of the honest negatives, and its
lesson is architectural: taste that turns on cut and proportion — much of what a tailor
means by taste — is not reachable from a global CLIP-style embedding at all, and future
work will need part-based, geometry- or pose-aware representations to reach it. The taste
we *do* measure at 0.684 is, correspondingly, the colour-and-harmony-flavoured slice the
encoder can see — real, but not the whole of taste.

![Fig 7](figures/fig7_dimension_r2.png)
*Figure 7. Held-out R² decoding each AesRec dimension from frozen FashionSigLIP. Colour and
visual harmony are strongly present; silhouette and wearability are not.*

**Table 2.** What predicts human pairwise preference (Surrey, image-disjoint). The ladder
spans §4–§5.

| Model | Accuracy | Isolates |
|---|---:|---|
| Chance (majority class) | 0.537 | — |
| VLM aesthetic dims (AesRec, 8) | 0.535 | explicit professional rubric |
| Photo confounds only | 0.573 | production value |
| Zero-shot style concepts (10) | 0.599 | nameable style directions |
| **Frozen FashionSigLIP critic** | **0.684** | tacit taste subspace |
| Human agreement (ceiling) | 0.732 | inter-annotator |

---

## 6. Taste is context-conditional — a scalar cannot be

The scalar picture assumes taste is a property of an image. It is not; it is a property of
an image *for a purpose*. We test this with **minimal pairs**: the same image presented in
two contexts, where the garment clearly suits one and not the other. Ground truth comes not
from the model under test but from dataset labels — the `usage` and `season` fields of the
fashion-product-images catalogue (a formal shirt suits an evening event, not a gym; a
winter coat suits a cold day, not a beach) and the garment cues of runway captions — from
which we generate **11,899** minimal pairs, plus **8,811** harder ones described below.
Contexts are sampled from rich occasion pools with varied phrasing (190 distinct prompts)
so no two pairs read alike.

The design yields a control that no experiment on beauty scores can offer. A per-image
scalar — any model that assigns one number to an image, be it a beauty score or a confound
detector — must assign the *same* number to both contexts of a pair, because the image is
identical. Its accuracy is therefore **exactly 0.500, by construction**, no matter how good
its taste. Against that floor, FashionSigLIP's image–context compatibility (the cosine
between the image embedding and the text embedding of the occasion) reaches **0.880**
overall (Fig. 3, Table 3), and the per-axis split is itself informative: formality (0.924)
and occasion (0.901) beat season (0.790), because visual formality cues — tailoring versus
sportswear — are strong, whereas weather-appropriateness must be *inferred* from a single
garment. Every point above 0.500 is context sensitivity a scalar model is *mathematically
incapable* of. Taste is not a number attached to an image.

Rung one is, however, partly *recognition* — the wrong context is the opposite pole (a gym
versus an opera), a contrast a garment recogniser passes without any fine judgment. We
therefore build a **hard** variant in which the wrong context is a near neighbour on an
ordered scale: a beach day against a *warm spring* afternoon, a formal wedding against a
*smart-casual dinner*, an intense gym session against a *casual brunch*. Here accuracy
falls to **0.639** (formality 0.633, season 0.649) and the mean compatibility margin
shrinks with it. The drop is the finding, not a disappointment: it quantifies exactly how
much of the easy 0.880 was coarse recognition and how much is genuine fine-grained
appropriateness. That a real signal *survives* the near-neighbour test — 0.639 sits well
above the 0.500 a scalar is nailed to — is the positive result; that it drops so far is the
honest boundary. We release both benchmarks.

![Fig 3](figures/fig3_context.png)
*Figure 3. Context-conditional accuracy by axis, easy (opposite-pole) versus hard
(near-neighbour). A per-image scalar is pinned at 0.500 by construction.*

**Table 3.** Context-conditional accuracy (scalar-model control = 0.500 by construction).
Easy uses opposite-pole wrong contexts; hard uses near neighbours.

| Axis | Easy | Hard |
|---|---:|---:|
| formality | 0.924 | 0.633 |
| occasion | 0.901 | — |
| season | 0.790 | 0.649 |
| **overall** | **0.880** | **0.639** |

---

## 7. Taste is structured disagreement

Every experiment so far pooled the annotators. But the ten judges agree with one another
only about 61% of the time, and that disagreement is not noise to be averaged away — it is
the structure of taste. We model it directly.

**Personalisation beats consensus.** We fit a *separate* Bradley-Terry taste vector for
each annotator and cross-test every vector against every annotator's held-out votes,
yielding a 10×10 matrix (Fig. 5). Applying an annotator's **own** taste reaches **0.763**;
applying **someone else's** reaches only **0.606**; and the pooled **consensus** model
reaches **0.675**. Two things are notable. Individual taste is real and linearly learnable
off a frozen encoder — the personalisation gain over consensus is +0.088. And personalised
accuracy *exceeds* the 0.732 crowd-agreement ceiling, which is not a contradiction: one
person is more self-consistent than the crowd, so predicting a single judge can beat
predicting the panel that the ceiling measures. The averaged score every prior fashion
aesthetic model optimises is, in this light, a target no single human actually holds.

**How much of taste is shared.** Geometrically, the ten taste vectors have a mean pairwise
cosine of 0.419, and about **48%** of each vector's energy lies on the shared consensus
direction, leaving **~52% personal**. Two annotators (#5 and #9) are essentially orthogonal
— genuinely independent tastes — while the closest pair (#1 and #2) aligns at 0.70. A
single scalar cannot represent a population whose members are, in the strong cases, at
right angles.

**Controversy is predictable.** If taste is structured disagreement, then *which looks
divide a panel* should itself be a signal. For pairs judged by at least three annotators we
predict whether the panel splits, and find the consensus-taste *margin* — how close the two
looks sit on the shared axis — predicts a split at **AUC 0.696**, versus **0.508** from raw
embedding distance. Near-ties in consensus taste are the controversial looks, and — the
control that matters — mere visual similarity is *not* what makes a pair contentious. This
"polarising-look detector" is a capability no scalar aesthetic scorer can express, and a
directly useful one: a stylist or a brand can be told not just how good a look is but how
much it will divide its audience.

**A mixture of a few tastes.** Full personalisation needs a model per person, which does
not scale. We therefore cluster the ten taste vectors into K latent **personas** and route
each annotator to their persona's model. Three personas reach **0.719** and four reach
0.724, against consensus 0.675 and personalised 0.763 (Fig. 6) — so roughly *half* the
personalisation gain is recovered by three models rather than ten, and the fourth persona
barely helps, marking three as the honest elbow. The clusters are stable with the geometry
above (the aligned pair #1/#2 shares a persona; the orthogonal #5 heads its own) and partly
interpretable: correlating each persona's utility with the AesRec dimensions reveals a
*harmony-and-polish mainstream* (persona one favours visual harmony, overall impression and
craftsmanship) alongside an *idiosyncratic minority* whose taste correlates with no named
dimension at all. Fashion taste is thus neither universal nor hopelessly individual; it is
**low-dimensional in personas**, which is exactly the structure a deployable stylist can
exploit.

![Fig 4](figures/fig4_personas.png)
*Figure 4. Own taste (0.763) > pooled consensus (0.675) > someone else's taste (0.606);
the dashed line is human agreement.*

![Fig 5](figures/fig5_cross_matrix.png)
*Figure 5. Cross-taste matrix: train on annotator i, test on annotator j. The bright
diagonal is personal taste.*

![Fig 6](figures/fig6_mixture.png)
*Figure 6. A few latent personas recover much of the personalisation gain; the fourth adds
little.*

**Table 4.** Taste is personal and low-K (Surrey, image-disjoint held-out accuracy).

| Model | Held-out accuracy |
|---|---:|
| cross-taste (someone else's) | 0.606 |
| consensus (1 model) | 0.675 |
| mixture, 3 personas | 0.719 |
| mixture, 4 personas | 0.724 |
| **personalised (10 models)** | **0.763** |

---

## 8. FashionGraph: the frozen eye in a system

The taste study shows what a frozen encoder lacks aesthetically and how external structure
supplies it. FashionGraph applies the same principle to the *relational* blindness of the
same encoder, and packages it as a working creative-director system. We describe the five
components in turn.

### 8.1 Mirror-node grounding

The core mechanism is direct **image→graph** grounding. Each designer and aesthetic node in
the symbolic graph is given a visual **mirror node** — a mean FashionSigLIP embedding of
that house's runway looks — and, alongside it, a k-nearest-neighbour index over ~2,200
labelled runway images spanning 11 houses (Bottega Veneta, Céline, Gucci, Balenciaga,
Prada, Marni, Jacquemus, Alexander McQueen, Rick Owens, Loewe, Acne Studios). A user's
outfit photo is embedded once and matched *image-to-image* against real collections; the
matched houses are then traversed in the symbolic graph for lineage and relations. Nothing
here is trained: the mirror nodes are means of frozen embeddings and the retrieval is
non-parametric. On the honest evaluation — designer recognition with **entire collections
held out**, so the model cannot memorise a season — this grounding reaches **top-1 ≈ 0.41,
top-3 ≈ 0.59, top-5 ≈ 0.65** against a 0.09 random baseline, i.e. roughly **4.6×** chance,
with bootstrap confidence intervals on 326 held-out looks. It is the paper's one hard system
number precisely because it is leakage-controlled and training-free; it establishes that the
frozen encoder already carries strong, generalising fashion structure that a graph can read.

**Table 1.** Cross-collection designer recognition (zero-training, image→image; entire
collections held out; n = 326).

| Metric | Result |
|---|---:|
| top-1 | 0.41 |
| top-3 | 0.59 |
| top-5 | 0.65 |
| random baseline (top-1) | 0.09 |
| **lift over random** | **~4.6×** |

### 8.2 The three-mode router and Fusion Context

FashionGraph is an agent-with-tools rather than a fixed pipeline. An LLM **router**
classifies each request (analyze / design / pattern / bootstrap / style / full-cycle) and
activates only the capabilities it needs, which are shared across three modes: **Personal
Stylist** (look review, lineage grounding, styling, look- and mood-boards), **Brand
Bootstrapper** (a guided interview yielding Brand DNA, positioning and a first-collection
direction), and **B2B Intelligence** (trend analysis, Brand-DNA extraction, collection and
pattern direction). Every capability reasons over a shared **Fusion Context** that fuses
**KG facts first** — precise, relational, traceable — then RAG passages, then session
memory, and a single **Output Contract** object selects depth (surface / detailed / expert)
crossed with format (chat / report / canvas). Because each heavy component is optional, the
system degrades gracefully: with the graph absent it still answers, only with less
grounding.

### 8.3 The self-growing ReAct agent

The graph and the retrieval index are static snapshots; an autonomous **ReAct** agent makes
the system live. Mid-reasoning the model decides whether it needs the knowledge graph, for
established relational facts, or a live web search, for anything current or unknown, in a
bounded Thought → Action → Observation loop with inline source citations, backend-agnostic
across local and API models. Crucially, after answering, the agent folds what it read back
into itself: page text is chunked, **extracted into KG triples**, and **indexed into RAG**
through the same ingestion pipeline used for books and encyclopaedic text, so the assistant
becomes measurably better-grounded with use rather than remaining frozen at deployment.

### 8.4 The Atelier infinite-canvas interface

FashionGraph is not a chat box. Its interface, *Atelier*, is a bespoke **infinite canvas**
the model works *on*, with a conversational rail alongside. Grounded in a design study whose
verdict was that *selection is the input and chat the escape hatch, never a blank canvas*,
the canvas seeds mode-tuned starter cards and renders every answer as a **typed, selectable
tearsheet** — styling with real colour swatches, a trend card with a scored gauge, a lineage
card drawn from the graph's own relations, brand DNA, a look review. The user can drop text
notes, sketch a silhouette for the model to analyse, and upload or drag in photos that render
and auto-review; connect objects with lines and **compose a group of garments into one
outfit in a single vision call**; refine any card in place with an instruction; and rely on
full persistence of the board across sessions.

### 8.5 The LoRA-adapted domain LLM and retrieval

The language layer is a provider-agnostic `chat()` seam over local (Ollama / MLX) or API
backends. To give the stylist an on-domain voice we assembled a **~775k-word** corpus
(fashion-history and theory books, OCR-recovered museum catalogues, criticism, a
fashion-blog set) and **3,070 instruction pairs manufactured from the knowledge graph
itself** — triples turned into question–answer pairs, multi-hop paths into "how are X and Y
connected" items, the fabric ontology into material questions — a deterministic,
hallucination-free construction. A LoRA adapter (Qwen2.5-3B, MLX on Apple Silicon) roughly
halved validation loss on held-out styling prompts and is served through the existing seam
with no upstream change. The adaptation is explicitly a *voice and behaviour* layer, not a
fact store: facts remain in RAG and the graph at inference, retrieved with reciprocal-rank
fusion and fused under the KG-first Fusion Context, so the model's fluency improves without
its factual grounding drifting.

**Feedback from the taste study.** The §7 findings are not decorative for the system: they
prescribe that the stylist's "sense of a stronger look" be a *frozen-feature,
context-conditional, persona-aware* head rather than a scalar beauty score, and they add the
polarising-look detector as a first-class output. Internal harness numbers for the language
and retrieval layers (KG-versus-RAG fact coverage, an LLM-judge preference, a fine-tune A/B)
are reported in the appendix and are, unlike the leakage-controlled 0.41 above, not claimed
as rigorous evidence.


---

## 9. Limitations and threats to validity

We take the threats in turn rather than gesturing at them.

**Dataset scale, age and synthesis.** Surrey has only 1,064 looks, dates from 2014, and
consists of controlled, rendered figures rather than in-the-wild photographs. Scale bounds
the statistical power of every claim and widens every confidence interval; age means the
taste we measure is a taste of its moment, and the concept directions that "win" in §5
(classic, tailored, faintly ornate) should be read as facts about these annotators in that
period, not timeless aesthetics; and the rendered, uniform presentation is exactly what
makes the set confound-*poor*. The clean confound floor of §4 is therefore a property of
this controlled setting and does **not** license the same claim on real runway or
street-style photography, where brand, lighting and production value co-vary with perceived
quality far more strongly.

**Number of annotators and persona stability.** The disagreement results rest on ten
judges. Ten is enough to establish that individual taste exists and that a low-K persona
structure recovers much of it, but it is too few to fix the *number* of personas with
confidence: the K=3 elbow is an honest reading, not a proof, and with clusters of two or
three members the interpretable persona descriptions (§7) are suggestive rather than
definitive, especially as those descriptions lean on only 400 VLM-scored looks with weak
per-dimension correlations. The direction of the finding is robust; the exact partition is
not, and a larger per-annotator dataset is the obvious way to harden it.

**The context benchmark's ground truth and difficulty.** The minimal-pair labels derive from
catalogue `usage`/`season` fields and caption cues, which are reliable but coarse, and rung
one's opposite-pole contrast is partly a recognition task, as the drop to 0.639 on the hard
variant makes explicit. The benchmark demonstrates that taste is context-conditional and
that a scalar is structurally blind to it; it does not yet probe the *hardest* aesthetic
minimal pair — the same look with one deliberate styling error (a broken colour rule, a
wrong shoe) holding photography fixed — which needs controlled image edits and expert labels
we flag as future work.

**Internal system metrics.** Only the leakage-controlled designer-recognition result (§8.1)
is offered as rigorous system evidence. The language- and retrieval-layer numbers —
KG-versus-RAG fact coverage, an LLM-judge preference, a fine-tune A/B — come from our own
harnesses, use judges and coverage heuristics we defined, and should be read as internal
development signals, not independent evaluation. We keep them in an appendix, labelled as
such, rather than in the claims.

**Generalisability and construct validity.** Two gaps bound the external reach of the work.
The taste results are established on frozen FashionSigLIP; a different encoder could shift
the absolute numbers, though the *structure* — confounds near chance, low-rank signal,
context-conditionality, disagreement — is unlikely to depend on the specific model.
More importantly, "taste" as operationalised here is *pairwise preference among rendered
looks by a small panel*; the construct we most want, expert judgment of styling quality on
real people in real contexts, is a further step that our confound-controlled framing is
designed to reach but has not yet reached at scale.

**On the honest negatives.** We regard the negatives as findings and have tried to explain,
not merely report, them. The encoder fine-tune failed by feature distortion, telling us the
pretrained representation is at its ceiling for this task under this data and that gains must
come from *how we read it*, not from moving its weights. The VLM rubric underperformed the
confound floor for reasons of quantisation, prior mismatch and instruction leakage (§5),
implying that natural-language rubrics are a lossy interface to a continuous aesthetic
signal. And silhouette's near-zero decodability tells us the encoder simply does not
represent garment geometry, so a whole register of taste — cut, fit, proportion — is out of
reach until representations carry structure the way they already carry colour. Each negative
points at a different future architecture, which is the most useful thing a negative can do.

---

## 10. Conclusion

A frozen fashion encoder is blind in two ways, and both are repaired the same way. It cannot
say what a look *means* relationally — whose it is, what it belongs with — and a knowledge
graph with visual mirror nodes restores that, reading designer lineage at ~4.6× chance
without a step of training. And it does not hold *taste* as the field assumes: not a scalar,
but a low-rank, largely tacit, context-conditional signal that is structured by
disagreement between people, recoverable as a small mixture of personas, and honest about
what it cannot see — cut and proportion most of all. The unifying lesson is that a
pretrained perceiver is improved less by retraining its eye than by giving it the right
scaffolding: a graph for structure, and a context and a person for taste. Future work is
already legible in the negatives — a confound-controlled minimal-pair benchmark on real
runway photography, few-shot assignment of new users to the persona mixture, a supervised
probe to name more of the tacit subspace, geometry-aware representations for the taste the
encoder cannot currently see, and the generative head that closes the design loop.

---

## Appendix A. Internal system-harness metrics

The numbers below evaluate the language and retrieval layers of FashionGraph (§8.2–§8.5).
They come from **our own harnesses** — judges, prompts and coverage heuristics that we
defined — and are reported here, separately from the paper's claims, as **internal
development signals rather than independent evaluation**. Unlike the leakage-controlled
designer-recognition result (Table 1, §8.1), they use no held-out adversarial protocol and
should not be read as rigorous evidence.

**Table A1.** Internal harness metrics (not independent evaluation).

| Metric (own harness) | Result | How to read it |
|---|---:|---|
| KG-grounded vs RAG-only answers — verifiable, correctly-attributed fact coverage | +38% | more traceable facts when the graph leads retrieval |
| Blind LLM-judge preference — KG-grounded vs ungrounded, position-debiased | ~63% | a model judge prefers grounded answers head-to-head |
| Fashion-LLM LoRA fine-tune — blind A/B for tone & specificity vs base | ~68% | on-domain voice preferred over the base model |

Each has a known weakness: fact-coverage depends on our extraction heuristic; the LLM judge
inherits the biases of the judging model; and the fine-tune A/B is a small, self-run
preference test. Promoting any of these into the main claims would require an independent
protocol (human raters, a pre-registered metric, external baselines), which we flag as
future work rather than assert here.

---

## References

*Working bibliography — author lists, venues and page numbers to be verified against the
primary sources before submission. arXiv identifiers are given where a formal citation is
still to be finalised.*

1. Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The
   method of paired comparisons. *Biometrika*, 39(3/4).
2. Chia, P. J., et al. (2022). Contrastive language and vision learning of general fashion
   concepts (**FashionCLIP**). *Scientific Reports* (2023).
3. Gaur, U., & Mikolajczyk, K. (2014). Aesthetics based on fashion images (**Surrey
   Aesthetics dataset**). *ICPR 2014*.
4. Hasler, D., & Süsstrunk, S. (2003). Measuring colourfulness in natural images. *SPIE/IS&T
   Electronic Imaging*.
5. Kong, S., Shen, X., Lin, Z., Mech, R., & Fowlkes, C. (2016). Photo aesthetics ranking
   network with attributes and content adaptation (**AADB**). *ECCV 2016*.
6. Kumar, A., Raghunathan, A., Jones, R., Ma, T., & Liang, P. (2022). Fine-tuning can distort
   pretrained features and underperform out-of-distribution. *ICLR 2022*.
7. Marqo (2024). **Marqo-FashionSigLIP**: fashion-tuned SigLIP embeddings. Technical report.
8. Murray, N., Marchesotti, L., & Perronnin, F. (2012). AVA: A large-scale database for
   aesthetic visual analysis. *CVPR 2012*.
9. Radford, A., et al. (2021). Learning transferable visual models from natural language
   supervision (**CLIP**). *ICML 2021*.
10. Ren, J., Shen, X., Lin, Z., Mech, R., & Foran, D. (2017). Personalized image aesthetics
    (**FLICKR-AES**). *ICCV 2017*.
11. Yang, L., et al. (2022). Personalized image aesthetics assessment with rich attributes
    (**PARA**). *CVPR 2022*.
12. Ye, W., Li, L., Li, M., Shen, Y., Wang, K., & Huang, J. X. (2026). **AesRec**: A dataset
    for aesthetics-aligned clothing outfit recommendation. arXiv:2602.03416.
13. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss for language–image
    pre-training (**SigLIP**). *ICCV 2023*.
14. *Enriching a fashion knowledge graph from product textual descriptions* (**Farfetch**).
    arXiv:2206.01087.
15. **FashionKLIP**: Enhancing vision-language pre-training with a fashion multimodal
    conceptual knowledge graph. *ACL 2023 (Industry)*.
16. *Knowledge graphs meet multi-modal learning: A comprehensive survey* (**KG4MM ↔ MM4KG**).
    arXiv:2402.05391.
17. *MR-MKG*: Multimodal reasoning with a multimodal knowledge graph. arXiv:2406.02030.
18. *MMGraphRAG*: multimodal graph-augmented retrieval. arXiv:2507.20804.
19. *Annotation-free multimodal knowledge graph construction*. arXiv:2503.12972.
20. Karpathy, A. (2024–2025). LLM Council: multi-advisor deliberation with anonymised peer
    review (methodology).

*(Positioning-only surveys — fashion computer-vision and recommender-system reviews — are
catalogued in `SOURCES.md` and cited in the thesis version; the full dataset list, including
those referenced but not central to results, is also there.)*

---

*Reproducibility.* All §4–§8 numbers are emitted by scripts in `experiments/` into
`experiments/out/*_results.json`; figures by `make_figures.py`; the full bibliography and
list of artifacts is in `SOURCES.md`; the structure and editing plan in `PAPER_OUTLINE.md`.
