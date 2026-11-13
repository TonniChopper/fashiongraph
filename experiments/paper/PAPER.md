# The Frozen Eye
### What a frozen fashion encoder knows about taste — confound-controlled, counterfactual, personal and nameable — and a knowledge-graph system that supplies the relations it cannot see

**Andrii Kozlov**\
Leibniz Universität Hannover\
Correspondence: `first.last@stud.uni-hannover.de` *(placeholder — set before submission)*

---

## Abstract

Fashion AI increasingly hands "taste" to models built for it: aesthetic scorers trained on
millions of photo ratings, or vision-language models asked to judge a look. We test both
against a plainer alternative, a linear Bradley-Terry head on a **frozen** fashion encoder,
on the Surrey pairwise dataset (266 studio photographs, each in four digitally altered body
shapes; ~70k "which looks better" votes from ten annotators). Three corrections to the usual
protocol change the picture: a split over *base photographs*, so that body-shape siblings
never straddle train and test; a converged solver; and an honest ceiling — how well nine
annotators predict the tenth, **0.676**. Under them: (i) the scores of four photo-aesthetic
models are at chance for fashion preference (0.505–0.520), and a local VLM judge answers by
position, not by look; (ii) a frozen FashionSigLIP head predicts an unseen person's vote at
**0.645**, and a **counterfactual factorisation** that uses the four body-shape siblings to
split each embedding into an outfit code and a body code reaches **0.654** — 77–82% of the
way from the photo-only floors to the human ceiling, agreeing with the panel majority about
as often as the dataset's own expert; (iii) taste is personal and compact — a **taste
field** with four numbers per person recovers 88% of full personalisation, and a population
prior over how people differ helps a newcomer from ten votes; (iv) most of the consensus can
be said in the words of a fashion knowledge graph, and the two main axes of disagreement it
names — *skirt or trousers*, *fitted or loose* — match the dataset's own labels, which the
naming never saw; (v) on a counterbalanced benchmark whose text-only and per-image baselines
are exactly 0.5, the encoder reads occasion and season from the image (0.847). Which pairs
will split a panel is predictable from unseen photographs (AUROC 0.635); our earlier estimate
of 0.696 did not survive the leak-free protocol. The taste study is one half of the paper.
The other is **FashionGraph**, a knowledge-graph-native system that grounds the same frozen
encoder in a symbolic fashion graph through visual mirror-node prototypes and, with no
training, recognises the designer of an unseen look at **~4.6× chance**. Both halves make one
argument: a frozen eye already sees most of what matters, and what it lacks — relations,
persons, contexts, names — comes from **structure around it, not from retraining it**.

---

## 1. Introduction

Ask a stylist whether an outfit is good and they will not give you a number. They will
say *"great idea, wrong shoes,"* or *"right for a wedding, not for you."* Taste is a judgment
about **what** a look is for and **whose** eye is judging. Yet the usual way to give a
machine taste is to regress one aesthetic score on averaged ratings, and the newer way is to
ask a vision-language model for a verdict. Both put the taste inside a model trained to have
it. We ask how much of it is already inside a model that was never trained for taste at all.

That question needs a strict protocol, and the first version of this study did not have
one. Surrey, the only public fashion dataset with pairwise votes per annotator, is built
from 266 studio photographs, each digitally altered into four body shapes; an image-level
split puts near-identical siblings (cosine ≈ 0.99) on both sides of it. A gradient-descent
solver that stopped early made full-dimensional heads look worse than compressed ones. And
the ceiling we read against, the mean majority share 0.732, is not an accuracy at all: ten
coin flips score 0.623 on it. We rebuilt the study on a base-photo-disjoint split, a
converged solver, ten paired splits, and a ceiling that answers the right question — how
well do nine annotators predict the tenth? (0.676). Section 3 documents the protocol;
`experiments/audit_checks.py` reproduces each artefact of the first version.

Under that protocol five findings emerge.

1. **Taste is not photography, and photo-aesthetic models do not see it.** Ten hand-made
   photo statistics barely clear chance; the scores of NIMA, MUSIQ, TOPIQ and the LAION
   aesthetic predictor are at chance, separately and together. A local VLM judge picks the
   right-hand image 99.8% of the time; only its log-probabilities, averaged over both orders,
   carry a weak signal.
2. **A frozen fashion encoder holds most of the learnable taste.** A linear head reaches
   0.645 on held-out votes, and our counterfactual factorisation 0.654 against a 0.676
   ceiling; it ranks unseen looks about as well as half the panel ranks them for the other
   half. No other encoder, aesthetic or general, adds to it.
3. **Taste is nameable in graph vocabulary.** Ten concepts from the FashionGraph knowledge
   graph carry 71% of the consensus signal above the confound floor; the named disagreement
   axes match the dataset's garment labels.
4. **Taste is context-conditional.** A per-image score is 0.5 by construction on our
   counterbalanced benchmark; the encoder reads occasion and season at 0.847.
5. **Taste is personal and low-dimensional.** A taste field — consensus plus a rank-3 person
   offset — recovers 88% of the personalisation gain with four numbers per person, and a
   prior over those numbers handles cold start.

The frozen eye is blind in another dimension too, and this is where the study meets a built
system. FashionSigLIP can tell a beige coat from a black one flawlessly, yet it cannot say
*whose* coat it is, *what* it belongs with, or *where its lineage runs* — relational
knowledge that lives in a graph, not in pixels. **FashionGraph** joins the two: every
designer and aesthetic node carries a visual mirror-node prototype, an outfit photo is
matched against ~2,200 labelled runway looks before the symbolic graph is traversed, and the
result — designer recognition at top-1 ≈ 0.41 on held-out collections, ~4.6× chance — needs
no training. The same graph also names the taste directions of §6, which is where the two
halves meet.

**Contributions.** (1) A leak-free protocol for pairwise fashion taste with an honest
leave-one-out ceiling, and an audit of how the image-level protocol inflates results (§3).
(2) The **Counterfactual Taste Field**: a frozen encoder, an outfit/body factorisation taken
from the dataset's sibling structure, and a Bradley-Terry utility with a consensus vector and
a low-rank person offset under a population prior (§3, §4, §8). (3) Evidence that
photo-aesthetic models and a VLM judge do not carry fashion taste (§5). (4) Naming of taste
directions in knowledge-graph vocabulary, validated against held-back labels (§6). (5) A
counterbalanced context benchmark with exact text-only and per-image controls (§7).
(6) **FashionGraph**, whose mirror-node grounding recognises designers zero-shot (§9).
Negative results are reported as findings.

---

## 2. Related work

**Computational aesthetics.** AVA (~250k photographs with 1–10 crowd ratings) [8] and AADB
(~10k images with eleven attributes) [5] frame aesthetics as a per-image score, and the
models trained on them — NIMA [23], MUSIQ [24], TOPIQ [25], the LAION aesthetic predictor
[26] — predict that score from a photograph. Their images are judged *as photographs*, so the
production cues we treat as confounds are part of their target. We use these models twice:
as the strongest available "it is just the photograph" floor, and as candidate taste
encoders. Fashion-AI surveys catalogue the wider aesthetics-and-personalisation landscape
[27].

**Personalised aesthetics.** FLICKR-AES and PARA model per-user preference on general images
and decompose judgment into a shared and a personal part [10, 11]; Ren et al. adapt a generic
aesthetic model to a user as an offset learned from few ratings [10], recent work does the
same for frozen VLM judges [21], and low-rank reward models personalise language models with
a few coordinates per user [22]. Our taste field borrows this structure — a consensus plus a
low-rank person offset with a population prior — and we cite it as borrowed. What differs is
the setting: *pairwise* fashion taste, ten densely overlapping annotators whose individual
votes were never averaged, and a ceiling that says how much of each person's vote is
predictable at all.

**Fashion pairwise aesthetics.** Surrey (Gaur & Mikolajczyk, 2014) [3] remains, to our
knowledge, the only public dataset that combines fashion imagery, pairwise judgments and
per-annotator votes. Its construction — studio photographs whose body shape was digitally
altered — is usually a nuisance. We turn it into a tool: the four siblings of a photograph
differ only in body, which gives a counterfactual split of every embedding (§4).

**VLM judges.** AesRec (2026) [12] scores outfits on eight professional dimensions with a
vision-language model and validates against an averaged expert panel; other work asks
whether multimodal models have good taste by comparing their verdicts with human labels [20].
Neither controls for photographic confounds or for the position of the two images. We find
that a 7B VLM's written pairwise verdict is pure position bias and that its order-averaged
log-probabilities carry a weak signal (§5).

**Concept decomposition and compositional benchmarks.** SpLiCE decomposes CLIP embeddings
into sparse combinations of human-readable concepts [31]; we apply the idea to the *weights*
of a taste model, with a vocabulary taken from our own knowledge graph, and check the names
against labels the vocabulary never saw (§6). Winoground scores image–caption matching on
counterbalanced quadruples so that neither a text-only nor an image-only model can succeed
[32]; our context benchmark adopts that design (§7).

**Frozen versus fine-tuned features.** Kumar et al. (2022) [6] show that fine-tuning can
distort pretrained features under limited data. An earlier attempt to fine-tune
FashionSigLIP for taste failed in that way, which is why every taste model here is a linear
read-out of frozen features.

**KG-native multimodal fashion.** Fashion knowledge graphs are typically built by NER and
entity linking over product text [14] and cannot look at an image; fashion vision models
(FashionCLIP [2], FashionKLIP [15], Marqo-FashionSigLIP [7]) have strong image–text
embeddings and no relational memory. Multimodal knowledge-graph work runs in two directions —
knowledge helping multimodal tasks (KG4MM) and multimodal signals building graphs (MM4KG)
[16–19]. FashionGraph does both: the graph grounds the stylist, and a vision-language model
reads runway imagery to write image-grounded edges back (§9).

---

## 3. Data, protocol and model

**Data.** Surrey consists of 1,064 images in 120 configurations of body shape (apple,
column, hourglass, pear), top (five types) and bottom (six types), with ~70,000 pairwise
votes from ten fashion-following annotators plus expert votes; 1,400 pairs were judged by
all ten. The images are **266 studio photographs, each digitally altered into four body
shapes**; the four siblings have embedding cosine ≈ 0.99. The photography is uniform, so the
dataset is confound-poor by construction (§10).

**Encoder and head.** Marqo-FashionSigLIP [7], frozen; 768-d image embeddings cached once.
Every taste model is a Bradley-Terry utility `u(x) = wᵀφ(x)` with `P(A ≻ B) = σ(u(A) − u(B))`
[1], fitted by Newton's method to convergence with a small ridge penalty.

**Protocol.** Test pairs contain only base photographs never seen in training (20% of base
photographs held out, together with all their siblings). Every number is the mean ± sd over
ten such splits, and comparisons between methods are paired by split. The main metric is
accuracy on held-out *individual votes*; we also report agreement with the panel majority on
the ten-annotator pairs, and the Spearman correlation between a model's utilities and the
panel's Bradley-Terry ranking of unseen looks.

**What a model can be expected to reach (Table 1).** Two annotators agree on 0.613 of pairs.
A model that predicts one person's vote without knowing the person cannot do better than the
panel itself, so the ceiling is the **leave-one-out majority — nine annotators predicting the
tenth: 0.676**. The panel's ranking of the looks is reliable (five annotators against the
other five, Spearman 0.728), and the dataset's expert agrees with the panel majority on 0.716
of pairs.

**Table 1.** Human reference points (ten-annotator pairs).

| Quantity | Value |
|---|---:|
| two annotators agree | 0.613 |
| **nine annotators predict the tenth (ceiling)** | **0.676** |
| item-level oracle, utilities fitted on the other nine | 0.686 |
| dataset expert vs panel majority | 0.716 |
| panel ranking, five annotators vs the other five (Spearman) | 0.728 |
| *mean majority share (earlier "ceiling"; ten coin flips score 0.623)* | *0.732* |

**The Counterfactual Taste Field.** The model has three parts, none of which touches the
encoder.

1. *Counterfactual factorisation.* The mean of a base photograph's four sibling embeddings
   is its **outfit code**; an image's deviation from that mean is its **body code** — a
   difference in which only the body changed. Both are projected to a few principal
   components (128 and 32), and the utility is linear in both.
2. *Taste field.* `u(x | p) = φ(x)ᵀ (w₀ + U z_p)`: a consensus vector `w₀`, the top-r
   directions `U` along which annotators depart from it (an SVD of per-person residual
   weights), and r coordinates `z_p` per person.
3. *Population prior.* A new person's offset from `w₀` gets a Gaussian prior estimated from
   the other annotators, so a few votes move them only along directions in which people are
   known to differ.

For deployment, the **outfit code alone** gives a body-blind critic: it ranks the garments,
not the body wearing them.

---

## 4. How much taste lives in a frozen encoder?

**Table 2.** What predicts a person's vote (held-out base photographs, 10 splits).
"Floor→ceiling" runs from the photo-confound floor (0.551) to the ceiling (0.676).

| Model | Individual votes | Floor→ceiling | vs panel majority | vs 8+/10 majority | ρ with panel ranking |
|---|---:|---:|---:|---:|---:|
| photo confounds (10) | 0.551 ± 0.027 | 0% | 0.544 | 0.568 | 0.27 |
| photo-aesthetic scores (4 models) | 0.521 ± 0.022 | — | — | — | ≈ 0 |
| confounds + aesthetic scores | 0.580 ± 0.020 | 23% | — | — | — |
| body-shape label only | 0.585 ± 0.008 | 27% | 0.697 | 0.738 | 0.35 |
| body + top + bottom labels (15) | 0.599 ± 0.015 | 39% | 0.688 | 0.749 | 0.47 |
| confounds + labels | 0.617 ± 0.014 | 53% | 0.702 | 0.757 | 0.54 |
| frozen FashionSigLIP | 0.645 ± 0.024 | 75% | 0.759 | 0.855 | 0.62 |
| **counterfactual factorisation** | **0.654 ± 0.022** | **82%** | **0.761** | **0.854** | **0.71** |
| human reference | 0.676 | 100% | 0.716 (expert) | — | 0.73 (5 vs 5) |

**Photography does not explain the votes.** A head on ten low-level statistics — brightness,
contrast, colourfulness [4], saturation, sharpness, edge density, entropy, resolution, aspect
ratio, warmth — reaches 0.551. Adding the scores of four photo-aesthetic models (§5) gives the
strongest photo-only floor we can build, 0.580.

**The frozen encoder gets close to the ceiling.** The same linear head on FashionSigLIP
reaches 0.645, and the factorised head 0.654: 82% of the way from the hand-confound floor to
the ceiling, and 77% from the stronger 0.580 floor. On the ten-annotator pairs it agrees with
the panel majority on 0.76 ± 0.05 of held-out pairs (about 50 per split) — about as often as
the dataset's expert (0.716) — and with strong majorities on 0.85. Its utilities rank unseen
looks with ρ = 0.71 against the panel, against 0.73 for half the panel ranking for the other
half. The dataset's own garment and body labels, which a designer of the study would reach
for first, get 0.599. With the solver converged, the full 768-d head is as good as any PCA
projection: the earlier claim that the signal is "low-rank" was an optimisation artefact.

**Counterfactual factorisation.** The body code is only 3.8% of the embedding variance, yet
body shape is decoded from it at 0.851 (four classes, chance 0.25), against 0.455 from the
full embedding: the encoder sees body shape, but outfit variance hides it. The two codes
carry different things. The outfit code alone reaches 0.627 overall and 0.626 on pairs with
the same body — a **body-blind critic**. The body code alone reaches 0.578 overall and 0.514
on same-body pairs, where it should be at chance. Together they give a small paired gain on
votes (+0.008 ± 0.009) and a large one on ranking (ρ 0.625 → 0.711). The body-shape label's
own utilities (apple −0.49, pear −0.02, hourglass +0.25, column +0.26) show what the body code
absorbs: part of what a Surrey-trained "taste" head learns is a preference for body types. A
stylist should rank garments with the outfit code and leave the body out.

![Fig 1](figures/fig1_ladder.png)
*Figure 1. What predicts a person's vote on unseen base photographs (mean ± sd, 10 splits).
Photo statistics and photo-aesthetic scores sit near chance; a frozen fashion encoder gets
within 0.02–0.03 of how well nine annotators predict the tenth.*

---

## 5. Do models trained for aesthetics see fashion taste?

If a frozen *fashion* encoder holds this much taste, models trained for aesthetics might
hold more. We embed Surrey with eight other frozen models and fit the same head (Table 3,
Fig. 2): four photo-aesthetic models through IQA-PyTorch, three general encoders (OpenCLIP
ViT-B/16 [9], DINOv2 ViT-B/14 [29], SigLIP-384 [13]), and the rating distribution of a local
VLM judge.

**Table 3.** Frozen encoders with the same linear head (held-out votes, 10 splits). "Fit"
decodes fitted vs loose tops (chance 0.55), "cut" flared / fitted / straight bottoms (chance
0.38).

| Encoder | Trained for | Linear head | Fused with FashionSigLIP | Own score | Fit | Cut |
|---|---|---:|---:|---:|---:|---:|
| FashionSigLIP | fashion image–text | **0.645** | — | — | 0.94 | 0.80 |
| DINOv2 ViT-B/14 | self-supervised | 0.630 | +0.002 ± 0.006 | — | 0.91 | 0.61 |
| OpenCLIP ViT-B/16 | general image–text | 0.622 | +0.003 ± 0.007 | — | 0.86 | 0.73 |
| SigLIP-384 | general image–text | 0.621 | +0.005 ± 0.004 | — | 0.83 | 0.75 |
| NIMA (AVA) | photo aesthetics | 0.595 | −0.005 ± 0.009 | 0.505 | 0.63 | 0.55 |
| Qwen2.5-VL-7B, rating distribution | VLM judge | 0.581 | +0.003 ± 0.007 | 0.571 | 0.62 | 0.38 |
| MUSIQ (AVA) | photo aesthetics | 0.571 | +0.005 ± 0.010 | 0.520 | 0.71 | 0.59 |
| LAION aesthetic predictor | photo aesthetics | 0.556 | −0.000 ± 0.006 | 0.507 | 0.71 | 0.46 |
| TOPIQ-IAA (AVA) | photo aesthetics | 0.541 | −0.016 ± 0.010 | 0.515 | 0.59 | 0.45 |

**Aesthetic scores are at chance.** The scalar each photo-aesthetic model was trained to
output predicts fashion preference at 0.505–0.520, the four together at 0.521; their
correlation with the panel ranking lies between −0.08 and +0.04. **Their features carry less
taste than any general encoder,** and **no encoder adds to FashionSigLIP** when fused — every
paired gain is within noise. The ordering follows how well an encoder knows garments (the
last two columns), not how well it knows photographic beauty; fashion tuning is worth about
two points over general encoders. What transfers from the aesthetics literature is its
modelling — distributions instead of means, priors over raters — not its features or scores.

**A VLM as the judge.** We show Qwen2.5-VL-7B [30] two looks side by side and ask which is
better, in both orders, reading the log-probabilities of the two answers. The written answer
is the right-hand look in 99.8% of 800 calls and flips with the order in 99.5% of 400 pairs;
taken at face value it agrees with the panel majority at 0.501. Averaging the log-probability
margin over both orders recovers a real but weak signal: 0.672 against the panel majority and
0.586 on individual votes, below the frozen head on both (0.76 and 0.645), at about 16 s per
call. Asking the same model for a 1–9 rating and reading the expected value gives a usable
single feature (0.571; ρ = 0.31 with the panel ranking) — the VLM's best showing here. This
replaces our earlier rubric experiment, whose eight scores had collapsed (the VLM gave
`silhouette = 8.5` to 383 of 400 looks); we withdraw its conclusion that silhouette is not
decodable from the encoder — fit and cut are decoded at 0.80–0.94.

![Fig 2](figures/fig2_zoo.png)
*Figure 2. Linear heads on frozen encoders (solid) and each model's own aesthetic score
(hatched). Scores trained on photo aesthetics are at chance for fashion preference; garment
knowledge, not photographic taste, orders the encoders.*

---

## 6. What is legible? Naming taste with the knowledge graph

A taste vector is a direction in a 768-d space. To say what it means we use the vocabulary of
our own knowledge graph: 1,295 concepts of types garment, material, silhouette, aesthetic,
trend, texture, property, colour, era and accessory, each embedded with the encoder's text
tower as "an outfit, ⟨concept⟩". An image's activation for a concept is the cosine between the
two embeddings after centring each modality to remove the modality gap. Because image and text
share the space, this needs no training.

**How much of the consensus is nameable.** We fit the Bradley-Terry head on k concept
activations chosen by greedy forward selection (Table 4, Fig. 3). Ten concepts carry 71% of the
frozen signal above the confound floor, forty carry 84%. The greedy picks themselves are poor
names — they include "weft yarn" and brand and product names, because selection picks whatever
completes a basis — so we name directions by their most correlated concepts instead. The
consensus reads as *elegant, feminine, details-oriented, high heels* against *oversized, loose,
relaxed*.

**Table 4.** Consensus critic from k named concepts (held-out votes; opaque frozen head 0.645,
confound floor 0.551).

| k | 1 | 3 | 5 | 10 | 20 | 40 |
|---|---:|---:|---:|---:|---:|---:|
| accuracy | 0.574 | 0.599 | 0.608 | 0.618 | 0.624 | 0.631 |
| share of the frozen signal above the floor | 25% | 51% | 61% | 71% | 77% | 84% |

**The axes of disagreement have names, and the names are right.** We name the top three
directions `U` of the taste field (§8) the same way and then test the names against Surrey's
garment labels, which the vocabulary never saw (Table 5). The first direction (28% of the
disagreement) is named *miniskirt, tights, short hemline* against *workwear, wide-leg pants,
tailored*; the labels say it separates skirts from trousers (R² = 0.59). The second (25%) is
named *corset-inspired, fitted, feminine* against *oversized, relaxed, boxy*; the labels say
fitted and ruffled tops against loose ones (R² = 0.66). The third (13%) is named *extravagance,
statement, skirt-and-jacket suits* against *minimalism* and is a looser match (loose jacket and
fitted skirt; R² = 0.36). Body shape explains 2–7% of each disagreement direction: **people
disagree about garments, not bodies.** With ten annotators, which individuals sit at each pole
is anecdotal; we report the axes, not the people.

**Table 5.** Named taste directions checked against held-back labels (standardised mean
differences of the direction score; R² of the score on all labels / on body shape only).

| Direction | KG names (most correlated concepts) | What the labels say | R² labels | R² body |
|---|---|---|---:|---:|
| consensus | elegant, feminine, details ↔ oversized, loose | ruffled top +0.87, loose top −0.59 | 0.23 | 0.06 |
| 1 (28%) | miniskirt, tights, short hemline ↔ workwear, wide-leg pants | skirts +0.5…+0.9, trousers −1.0…−0.05 | 0.59 | 0.02 |
| 2 (25%) | corset-inspired, fitted ↔ oversized, relaxed, boxy | fitted/ruffled tops +0.4…+0.9, loose −0.9 | 0.66 | 0.03 |
| 3 (13%) | extravagance, statement ↔ minimalism | loose jacket +0.71, fitted skirt +0.94 | 0.36 | 0.07 |

![Fig 3](figures/fig3_named.png)
*Figure 3. A consensus critic built from k named KG concepts; labels give the share of the
frozen signal above the confound floor.*

---

## 7. Taste is context-conditional

The scalar picture assumes taste is a property of an image; a stylist judges an image *for a
purpose*. Our first context benchmark tested this with minimal pairs from the fashion-product
catalogue (`usage` and `season` labels) and reported 0.880 (easy) and 0.639 (hard). Its
control was incomplete: a per-image score is pinned at 0.5 there, but a model that ignores the
image and only compares the two context phrases scored 0.76 on the easy set and 1.00 on the
hard one, because each phrase almost always appeared on the same side.

**Benchmark v2.** We rebuilt it as Winoground-style quadruples [32]: two catalogue images and
two context phrases, where image A suits context A and image B suits context B. Every phrase
appears equally often as the right and the wrong context, so the image-blind text prior is
**exactly 0.500 — measured, not assumed** — and a per-image score is still 0.5 by construction.
There are 4,200 quadruples (5,291 images, 235 phrases) over seven boundaries, three easy
(opposite poles: formal vs athletic, traditional vs athletic, cold vs hot) and four hard (near
neighbours: formal vs casual, casual vs athletic, cold vs mild, hot vs mild), 600 each. We
report the per-image *pair* score (comparable to the first version) and three strict scores:
*text* (both images choose the right context), *image* (both contexts choose the right image)
and *group* (all four comparisons right; chance 1/6).

**Table 6.** Context benchmark v2 (FashionSigLIP image–text cosine; no training).

| | n | pair | text | image | group |
|---|---:|---:|---:|---:|---:|
| random | | 0.500 | 0.250 | 0.250 | 0.167 |
| image-blind text prior | 4,200 | 0.500 | 0.000 | | |
| **all** | 4,200 | **0.847** | 0.712 | 0.532 | **0.465** |
| easy boundaries | 1,800 | 0.906 | 0.818 | 0.613 | 0.564 |
| hard boundaries | 2,400 | 0.803 | 0.632 | 0.472 | 0.390 |
| formal vs athletic | 600 | 0.936 | 0.872 | 0.713 | 0.665 |
| formal vs casual | 600 | 0.876 | 0.752 | 0.583 | 0.493 |
| cold vs mild | 600 | 0.728 | 0.512 | 0.363 | 0.272 |

The signal survives the control the first version lacked: 0.847 per image against an exact
0.5, and 0.465 on the strict group score against 0.167. Two patterns are informative. Choosing
the context for a garment (text 0.712) is much easier than choosing the garment for a context
(image 0.532): some garments sit close to every occasion phrase, an offset a per-image
comparison cannot see. And occasion is read better than temperature — formal vs casual stays at
0.876, while grading inside a temperature range (cold vs mild) is the weakest boundary. Any
model that assigns one score per image is structurally at 0.5 on this benchmark; we release it.

![Fig 4](figures/fig4_context.png)
*Figure 4. Context benchmark v2 by boundary. A per-image scalar and a text-only prior both
score 0.5 on the pair metric by construction.*

---

## 8. Taste is structured disagreement

Every experiment so far predicted one person's vote without knowing who they are, and the
ceiling for that is 0.676. Knowing the person changes the ceiling.

**Personal taste is real and compact (Table 7, Fig. 5).** On the factorised features, a model
fitted on someone else's votes reaches 0.594, the consensus 0.653, and each person's own full
model (160 weights) 0.711 — above the non-personal ceiling, as it should be. The vectors are
not noise: two halves of one annotator's data give taste vectors with cosine 0.94, two
different annotators 0.42. The taste field recovers most of the gap with almost no parameters:
rank 2 (three numbers per person) 0.695, **rank 3 (four numbers) 0.704 — 88% of the
personalisation gain**. Clustering annotators into hard personas does worse for the same
budget (K = 3: 0.685, 55%). People do not fall into a few types; they sit at different points
along a few shared axes — the axes §6 names.

**Table 7.** Taste is personal (factorised features, held-out votes of the same person).

| Model | Parameters per person | Held-out votes | Share of the personalisation gain |
|---|---:|---:|---:|
| someone else's taste | — | 0.594 ± 0.019 | — |
| consensus | 0 | 0.653 ± 0.021 | 0% |
| hard personas, K = 3 | cluster id | 0.685 ± 0.018 | 55% |
| hard personas, K = 4 | cluster id | 0.695 ± 0.014 | 73% |
| taste field, rank 2 | 3 numbers | 0.695 ± 0.015 | 72% |
| **taste field, rank 3** | **4 numbers** | **0.704 ± 0.015** | **88%** |
| own full model | 160 weights | 0.711 ± 0.012 | 100% |

**Cold start (Fig. 6).** For a newcomer we hold one annotator out, learn the consensus, the
field and the prior from the other nine, and fit the newcomer from k of their votes. The
population prior beats the consensus of the other nine (0.635) from the first ten votes
(0.642) and reaches 0.669 at 160 and 0.676 at 640. Assigning the newcomer to one of three hard
personas never beats consensus by much (0.622–0.640), and the newcomer's votes alone need about
160 to reach 0.62.

**Which pairs will divide a panel (Fig. 7).** On the 1,400 pairs judged by all ten we predict
how much the panel splits (disagreement = 1 − |2s − 1|, s the share of votes for one look) with
models that never saw those pairs, their images or their siblings (five-fold cross-fitting over
base photographs). The target is itself noisy: disagreement measured on five annotators
correlates with the other five at only 0.20, which caps any predictor at a Spearman correlation
of about 0.58. The consensus margin — how close the two looks sit on the shared axis —
correlates at 0.252 ± 0.012 and separates split panels (≤ 6/10) from near-unanimous ones
(≥ 8/10) at **AUROC 0.635 ± 0.008**. Photo confounds and raw embedding distance are near chance
(0.524 and 0.523): visual similarity is not what makes a pair contentious. Our earlier estimate
of 0.696 came from a consensus vector trained on a random pair split that overlapped the scored
pairs; with the leak removed, the earlier definition gives 0.601. The natural field-based
detector — the spread of the ten personal predictions — does **not** beat the margin (0.614;
margin + spread 0.640, a paired +0.005 ± 0.004). Most of the spread is the mechanical effect of
near-ties: measured in logits, before the sigmoid, it falls to 0.524. A small residual remains
(partial Spearman 0.095 given the margin), consistent with structured rather than random
disagreement, but too weak to sell as a better detector.

![Fig 5](figures/fig5_personal.png)
*Figure 5. Taste field vs hard personas. Four numbers per person recover 88% of what a full
personal model gains over consensus.*

![Fig 6](figures/fig6_fewshot.png)
*Figure 6. Cold start: a prior over how people differ helps from ten votes; picking a persona
does not.*

![Fig 7](figures/fig7_polarisation.png)
*Figure 7. Predicting which pairs split a panel, on photographs the models never saw. The
consensus margin carries the signal; the spread of personal predictions adds little.*

---

## 9. FashionGraph: the frozen eye in a system

The taste study shows what a frozen encoder lacks aesthetically and how external structure
supplies it. FashionGraph applies the same principle to the *relational* blindness of the
same encoder, and packages it as a working creative-director system. We are careful to
separate two things a reviewer should not conflate: a **single measured, leakage-controlled
result** (§9.1, the paper's one hard system number), and the **engineering scaffolding**
that surrounds it (§9.2), which we describe for completeness but do **not** advance as a
scientific claim.

### 9.1 Mirror-node grounding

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

### 9.2 The surrounding system (engineering, not a scientific claim)

The grounding of §9.1 sits inside a working system, which we summarise here as engineering
context rather than as evaluated contributions. FashionGraph is an agent-with-tools: an LLM
**router** activates only the capabilities a request needs across three modes (personal
stylist, indie brand bootstrapper, B2B trend intelligence), and each reasons over a shared
**Fusion Context** that fuses knowledge-graph facts first, then retrieval passages, then
memory, under an **Output Contract** that selects depth and format; every heavy component is
optional, so the system degrades gracefully. An autonomous **ReAct** agent decides
mid-reasoning between the graph and live web search and, after answering, folds what it read
back into itself — chunking, triple extraction and RAG indexing through one ingestion
pipeline — so the assistant grows rather than staying frozen at deployment. A LoRA adapter
(Qwen2.5-3B, MLX) trained on a ~775k-word domain corpus and ~3,070 graph-manufactured
instruction pairs supplies an on-domain *voice*, with facts kept in retrieval and the graph
at inference so fluency improves without factual drift. The interface, *Atelier*, is a
bespoke infinite canvas the model works *on*, rendering answers as typed, selectable
tearsheets with on-canvas sketching, upload-and-review and single-call outfit composition.
None of these components is claimed as a scientific result; their internal harness numbers
(KG-versus-RAG fact coverage, an LLM-judge preference, a fine-tune A/B) are in Appendix A,
explicitly labelled as non-independent development signals rather than evidence.

The taste study is not decorative for this system. It prescribes the stylist's "sense of a
stronger look": a body-blind outfit read-out of the frozen encoder (§4), conditioned on context
(§7) and on a few numbers per user under a population prior (§8), and explained in the graph's
own vocabulary (§6) — instead of a scalar beauty score that partly ranks bodies. It also adds a
modest panel-split flag (§8). This is the one place the engineering and the science meet, with
the science informing the system.

---

## 10. Limitations and threats to validity

**One small, controlled dataset.** Surrey has 266 base photographs from 2014, uniformly shot
and digitally altered in body shape. Scale widens every interval (sd 0.01–0.03 between
splits); age means the taste we measure, and the names in §6, describe these annotators in that
period; and the uniform photography is what makes the confound floor low. The floor therefore
does **not** transfer to runway or street photography, where brand, lighting and production
value co-vary with perceived quality. Our photo-aesthetic baselines matter more there, as
controls, than here.

**Ten annotators.** Ten is enough to show that individual taste exists and that a few shared
axes carry most of it; it is too few to fix the rank of the field with confidence or to say
anything about the individuals at each pole. The polarisation target is noisy for the same
reason (reliability ≈ 0.33 at ten votes per pair).

**What the counterfactual split needs.** The factorisation relies on Surrey's sibling
structure — the same photograph in four bodies. On data without such siblings, the body code
has to come from somewhere else (pose or body-shape estimates, or counterfactual edits), and we
have not tested that.

**Naming.** Concept activations depend on the text tower and on the prompt template, and our
vocabulary comes from a graph we built ourselves. The label check (§6) guards against
fabricated names for the first two directions; the third is a looser match and the consensus
names are not checkable against labels at all.

**The context benchmark** derives its truth from coarse catalogue labels (`usage`, `season`) on
product photographs, not on worn looks; it shows that the encoder conditions on context, not
that it knows what a stylist would choose for an occasion. The hardest minimal pair — the same
look with one deliberate styling error — needs controlled edits and expert labels.

**Internal system metrics.** Only the leakage-controlled designer-recognition result (§9.1) is
offered as system evidence; the language- and retrieval-layer numbers in Appendix A come from
our own harnesses.

**What we corrected.** The first version of this study reported an image-level split, an early
stopped solver and a mean-majority "ceiling"; several of its claims (low-rank signal, silhouette
not decodable, a VLM rubric below the confound floor, personalisation at 0.763, a polarisation
AUC of 0.696, a context benchmark without a text-only control) do not survive. The audit script
and both protocols are in the repository so that the difference can be checked.

---

## 11. Conclusion

A frozen fashion encoder, read by a linear head, predicts an unseen person's vote within
two to three points of how well nine annotators predict the tenth. Models trained to judge
photographic beauty do not see this taste, and a VLM asked for a verdict answers by position.
What the encoder lacks is not perception but structure: a split of the image into what was
chosen (the outfit) and what was given (the body); a person, located by four numbers on a few
shared axes; a context to be right for; and words, which a fashion knowledge graph supplies and
the dataset's own labels confirm. The same is true of the other half of the paper, where the
graph supplies the relations the encoder cannot see. We therefore suggest three defaults for
work on aesthetic preference: a **confound floor that includes learned aesthetic scores**, an
**honest leave-one-out ceiling** on a split that respects the data's construction, and
**disagreement- and context-aware evaluation** instead of one number against a pooled mean. The
next step is a benchmark on runway photography — pairs within one show, where venue, light and
photographer are constant by construction, with each vote tied to a person and an occasion — on
which the context term of the taste field (`u = φᵀ(w₀ + U z + V c)`) can finally be trained.
Beyond measurement, the same retrieval stack invites a retrieval-augmented generative head
[28], turning look analysis into look synthesis.

---

## 12. Ethics and broader impact

The Surrey judgments come from an anonymised research panel with no personal identifiers.
Although we model taste per annotator, the annotators are latent indices, and the axes of the
taste field are directions of preference over garments, **not** demographic groups — we
neither infer nor use protected attributes. Runway imagery and the fashion-book corpus are used
under research terms and are not redistributed.

Two risks deserve naming. First, **bodies**: a taste model trained on Surrey learns, among other
things, a preference for some body shapes over others (§4). Shipping such a head in a stylist
would rank people, not clothes. The body-blind outfit code is our mitigation and should be the
default in any deployment. Second, **bias and homogenisation**: taste learned from any panel
encodes that panel's moment — Surrey's is Western and from 2014 — and systems that optimise one
notion of "good" can flatten taste. The disagreement-aware framing surfaces plurality rather
than collapsing it, and a panel-split flag could as easily be used to suppress divisive but
original design as to highlight it. Personalisation, if deployed, should be transparent, opt-in
and built on preferences a user expressed, not on inferred attributes.

---

## Appendix A. Internal system-harness metrics

The numbers below evaluate the language and retrieval layers of FashionGraph (§9.2).
They come from **our own harnesses** — judges, prompts and coverage heuristics that we
defined — and are reported here, separately from the paper's claims, as **internal
development signals rather than independent evaluation**. Unlike the leakage-controlled
designer-recognition result (Table 1, §9.1), they use no held-out adversarial protocol and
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

---

## Acknowledgments

*(Placeholder — to be completed before submission: advisor(s), funding, compute resources,
and colleagues who reviewed drafts.)*

---

## References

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
    for aesthetics-aligned clothing outfit recommendation. arXiv:2602.03416 (February 2026).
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
20. *Do Multimodal Large Language Models Have Good Taste?* PACLIC 2025.
21. *Undertone: Personalizing frozen VLM aesthetic judges from few ratings.* arXiv:2609.27110
    (2026).
22. Bose, A., et al. (2025). *LoRe: Personalizing LLMs via low-rank reward modeling.*
23. Talebi, H., & Milanfar, P. (2018). **NIMA**: Neural image assessment. *IEEE TIP*, 27(8).
24. Ke, J., Wang, Q., Wang, Y., Milanfar, P., & Yang, F. (2021). **MUSIQ**: Multi-scale image
    quality transformer. *ICCV 2021*.
25. Chen, C., et al. (2024). **TOPIQ**: A top-down approach from semantics to distortions for
    image quality assessment. *IEEE TIP*.
26. Schuhmann, C., et al. (2022). LAION-5B: An open large-scale dataset for training next
    generation image-text models (with the **LAION aesthetic predictor**). *NeurIPS 2022
    Datasets and Benchmarks*.
27. Khalid, L., & Gong, W. (2026). *Exploring AI in Fashion: A Review of Aesthetics,
    Personalization, Virtual Try-On, and Forecasting.* Multimedia Systems. arXiv:2101.08301.
28. Sanguigni, F., Morelli, D., Cornia, M., & Cucchiara, R. (2025). *Fashion-RAG:
    Multimodal Fashion Image Editing via Retrieval-Augmented Generation.* arXiv:2504.14011.
29. Oquab, M., et al. (2024). **DINOv2**: Learning robust visual features without supervision.
    *TMLR*.
30. Bai, S., et al. (2025). **Qwen2.5-VL** technical report. arXiv:2502.13923.
31. Bhalla, U., Oesterling, A., Srinivas, S., Calmon, F. P., & Lakkaraju, H. (2024).
    Interpreting CLIP with sparse linear concept embeddings (**SpLiCE**). *NeurIPS 2024*.
32. Thrush, T., et al. (2022). **Winoground**: Probing vision and language models for
    visio-linguistic compositionality. *CVPR 2022*.

---

*Reproducibility.* Every taste number is produced by a script in `experiments/` with results in
`experiments/out/`: `taste_v2.py` (ceilings, ladder, encoder zoo, personalisation, cold start),
`embed_zoo.py` (other encoders), `vlm_judge.py` (VLM judge), `name_directions.py` and
`name_directions_check.py` (§6), `context_v2.py` (§7), `polarisation.py` (§8),
`audit_checks.py` (what changed against the first version), and `make_figures.py`. All but the
embedding steps run on numpy in minutes. Code and the context benchmark will be available at
`https://github.com/TonniChopper/fashiongraph`. The Surrey dataset is obtainable from its
original authors; the Vogue runway imagery and fashion-book corpus are research-only and are
not redistributed.
