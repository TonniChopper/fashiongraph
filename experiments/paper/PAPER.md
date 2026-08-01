# The Frozen Eye
### A frozen fashion encoder is blind to relational meaning and to taste — a knowledge-graph system that restores the first, and a confound-controlled study that dissects the second

**Paper draft (~8 pages).** Taste-first structure per the council verdict
(`PAPER_OUTLINE.md`); the fuller system+thesis version is `THESIS_DRAFT.md`. Every
number in §4–§7 is produced by a script in `experiments/` with results in
`experiments/out/*_results.json`; figures by `make_figures.py`; sources in
`SOURCES.md`.

---

## Abstract

A modern fashion encoder is a superb *perceiver* of surfaces, and the field has taken
the next step on faith: score an outfit's "aesthetics" on a single learned scale
trained on averaged human ratings. We argue that scalar aesthetic score is the wrong
object, and we show it. Using a **frozen** FashionSigLIP encoder and the Surrey
pairwise dataset (1,064 looks, ~70k "which looks better" judgments from 10 annotators),
we find: (i) low-level photo **confounds barely beat chance** (0.573 vs 0.537, human
agreement 0.732), so preference is semantic, not production value; (ii) a linear head
on the frozen encoder recovers most of the human-agreement signal (0.684) but it is
**low-rank and largely tacit** — zero-shot style concepts explain ~24%, and an explicit
VLM aesthetic rubric does *worse* than the confound floor; (iii) taste is
**context-conditional** — on minimal pairs that hold the image fixed and change only
the occasion, a per-image scalar is **0.500 by construction** while the encoder reaches
0.88; (iv) taste is **structured disagreement** — modelling the raw per-annotator
votes, personalisation beats consensus (0.763 vs 0.675) and a few latent **personas**
recover half that gain; polarising looks are themselves predictable. Several results
are honest negatives. The taste study is one half of a larger argument. Its other half
is **FashionGraph**, a knowledge-graph-native multimodal system that grounds the *same*
frozen encoder in a symbolic fashion graph — visual "mirror-node" prototypes and
image→graph matching against labelled runway collections — and, with **no training**,
reads an outfit's designer lineage at **~4.6× chance** (cross-collection top-1 ≈ 0.41).
Around this grounding it composes a VLM look-reviewer, retrieval, a self-growing agent,
and an infinite-canvas interface, and the taste findings feed back as a persona-aware,
context-conditional stylist. The throughline unifies both halves: a frozen eye is blind
to **relational meaning** and to **taste**, and both gaps close through **scaffolding —
a graph for structure, personas and context for taste — not retraining**.

---

## 1. Introduction

Ask a stylist whether an outfit is good and they will not give you a number. They will
say *"great idea, wrong shoes,"* or *"breaks the rule but pulls it off."* Taste is not
a point on a beauty axis; it is a judgment about **what** the look is for and **whose**
eye is judging. Yet the dominant way to make a machine "have taste" is to regress a
single aesthetic score against averaged human ratings — and to trust it.

There is an obvious reason to distrust it. On photographs, an aesthetic score is easily
confounded with brightness, sharpness, resolution, and production polish, so a model
that appears to rank *taste* may in fact be ranking *photography*. Before we credit a
model with taste at all, its signal has to survive separation from these confounds.
That is the question this paper opens with — *does the machine have taste, or just good
lighting?* — and the answer turns out to reshape the object of study.

We take a deliberately austere setup: the encoder stays **frozen** throughout (an
earlier attempt to fine-tune it for taste failed, consistent with known feature
distortion under small data), and we only ever fit a linear Bradley-Terry head, on an
**image-disjoint** split, against an honestly-computed human-agreement ceiling. Under
those constraints, four findings emerge, each retiring a piece of the scalar picture:

1. **Photo quality is not taste.** Low-level confounds barely clear chance; the
   human-agreed signal on Surrey is semantic.
2. **The taste a frozen encoder holds is low-rank and mostly tacit.** A linear read-out
   reaches 0.684, but named style concepts and an explicit professional VLM rubric
   capture little of it — the rubric does *worse* than the confounds.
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
yet it cannot say *whose* coat it is, *what* it belongs with, or *where its lineage
runs* — relational knowledge that lives in a graph, not in pixels. Fashion knowledge
graphs, meanwhile, are almost always purely symbolic: they know that Bottega and Margiela
are connected but cannot look at an image. **FashionGraph** joins the two. Every
designer/aesthetic node carries a visual **mirror-node** prototype, and an outfit photo
is matched image-to-image against ~2,200 labelled runway looks across 11 houses before
the symbolic graph is traversed for lineage — turning *"reads minimalist"* into *"nearest
to Marni FW-26 and Rick Owens; lineage traces to Margiela."* With **zero training**, this
grounding recognises the designer of an unseen look at **top-1 ≈ 0.41, ~4.6× chance**, on
a split that holds out entire collections. Around that core, FashionGraph is a working
creative-director system — a router over three modes (personal stylist, indie brand
bootstrapper, B2B trend intelligence), a VLM look-reviewer, KG-fused retrieval, a
LoRA-adapted domain LLM, an autonomous ReAct agent that grows its own graph from what it
reads, and a bespoke infinite-canvas interface the model works *on*. The taste findings
close the loop, turning the stylist persona-aware and context-conditional and giving it a
detector for looks that will divide an audience.

Both halves make the same point. A frozen eye is blind to **relational meaning** and to
**taste**; **scaffolding — a graph for structure, personas and context for taste — is
what restores sight, without retraining the eye.**

**Contributions.** (1) **FashionGraph**, a knowledge-graph-native multimodal fashion
system whose visual mirror-node grounding recognises designers zero-shot at ~4.6× chance
(§8). (2) A confound-controlled analysis showing a frozen fashion encoder carries a real
but low-rank, largely tacit taste signal (§4–§5). (3) A released **context-conditional
minimal-pair benchmark** and the demonstration that taste cannot be a scalar (§6). (4) A
model of **taste as structured disagreement** — personalisation, personas, and a
polarising-look detector (§7). Several results are reported as honest negatives.

---

## 2. Related work

**Computational aesthetics and taste.** General image-aesthetics work (AVA, AADB) and
personalised aesthetics on general images (PARA, FLICKR-AES) establish that aesthetic
judgment has both a shared and a personal component; we bring the personal/disagreement
view to *fashion*. In fashion specifically, Surrey (Gaur & Mikolajczyk, 2014) remains,
to our knowledge, the only public dataset combining fashion images, *pairwise* "which
looks better" judgments, and *per-annotator* votes. Recent VLM-scored efforts —
AesRec (2026), and pairwise "suits-the-wearer" collection at scale — take the "average
the panel, let a VLM score" route, controlling no confounds and modelling no
disagreement; §5–§7 are precisely the gaps they leave, and §5 reuses AesRec's taxonomy.

**Frozen vs fine-tuned features.** Fine-tuning a pretrained encoder can distort its
features under small data (Kumar et al., 2022); our own encoder-fine-tune for taste
failed the same way, motivating the frozen-encoder-plus-linear-head protocol.

**KG-native multimodal fashion.** Fashion knowledge graphs are largely symbolic
(Farfetch-style NER + entity linking), while fashion vision models are KG-less; joining
them — visual "mirror-node" prototypes and image→graph grounding — instantiates the
KG4MM ↔ MM4KG duality (§8), an underexplored gap for fashion reasoning.

*(To be expanded with the full citation set from `SOURCES.md`: fashion-CV and
recommender-system surveys for positioning; FashionCLIP/FashionKLIP/Marqo-FashionSigLIP;
MR-MKG, MMGraphRAG, annotation-free MMKG.)*

---

## 3. Setup

**Data.** Surrey: 1,064 rendered full-body looks across 120 configurations (body-shape
× top × bottom), ~70,000 pairwise "which looks better" judgments from 10
fashion-following annotators. As a *controlled* set it is confound-**poor** by
construction — an advantage for isolating taste, a limitation for external validity
(§9).

**Encoder and head.** Marqo-FashionSigLIP, **frozen**; we cache 768-d embeddings and fit
only a linear Bradley-Terry utility `u(x)=w·φ(x)`, `P(A≻B)=σ(u(A)−u(B))`.

**Protocol.** All accuracies are pairwise on an **image-disjoint** split (test-pair
images never seen in training), fixed seed. Because most pairs are judged once, the
naive per-pair-majority ceiling (0.946) is inflated; we use the honest ceiling —
**inter-annotator agreement on multiply-judged pairs = 0.732**. Chance (majority class)
is 0.537.

---

## 4. How much taste lives in a frozen encoder?

*(prose to finalise — facts fixed)* A head on **only** low-level confounds (brightness,
contrast, colourfulness, sharpness, resolution, …) reaches **0.573**, barely above
chance and far below human agreement: photo quality is not taste (Fig. 1). The *same*
head on frozen FashionSigLIP reaches **0.684**, closing ~70% of the confound→human gap
with the encoder untouched; accuracy peaks at PCA-256 and *drops* at full 768-d, so the
signal is a compact, low-rank subspace (Fig. 2). Fine-tuning the encoder for taste
failed (feature distortion), which is why we read only a linear head.

![Fig 1](figures/fig1_ladder.png)
*Figure 1. What predicts human preference (image-disjoint).*

![Fig 2](figures/fig2_pca_sweep.png)
*Figure 2. The taste signal is low-rank.*

---

## 5. What is legible? Taste is largely tacit

*(prose to finalise — facts fixed)* Ten zero-shot FashionSigLIP text-concept axes fit a
head of **0.599** (≈24% of the frozen signal). Scoring each look 1–10 on **AesRec's 8
professional dimensions** with a 7B VLM and fitting the head gives **0.535** — *below*
the confound floor: an explicit rubric is a worse taste predictor than a cheap linear
direction. Yet the encoder *does* linearly encode some dimensions (held-out R²): colour
and visual harmony ≈0.55, materiality/craftsmanship ≈0.3, but silhouette ≈0.01 and
wearability <0 (Fig. 7). Some aesthetic concepts live in the representation; taste is
not the ones we can name.

![Fig 7](figures/fig7_dimension_r2.png)
*Figure 7. Which named aesthetic concepts are linearly present in the frozen space.*

---

## 6. Taste is context-conditional — a scalar cannot be

*(prose to finalise — facts fixed)* We build **minimal pairs**: the same image with two
occasions, ground truth from dataset labels (never the model under test). A per-image
scalar scores both contexts identically — **0.500 by construction** — while
FashionSigLIP's image-text compatibility reaches **0.880**. On a *hard* near-neighbour
variant (beach vs *warm spring*; formal wedding vs *smart-casual dinner*) it drops to
**0.639**, still well above 0.5: much of the easy score is recognition, but real
fine-grained appropriateness survives (Fig. 3). The benchmark (11,899 pairs + 8,811
hard) is released.

![Fig 3](figures/fig3_context.png)
*Figure 3. Context-conditional accuracy; a scalar is stuck at 0.5.*

---

## 7. Taste is structured disagreement

*(prose to finalise — facts fixed)* The 10 annotators agree only ~61% with each other.
Fitting a **separate** taste vector per annotator (Fig. 5), applying your **own** taste
reaches **0.763** — above the crowd ceiling — vs **0.606** for someone else's and
**0.675** for pooled consensus (Fig. 4). ~48% of each person's taste is shared, ~52%
personal; two annotators are nearly orthogonal. Controversy is predictable: the
consensus-taste margin flags a split panel at AUC 0.696 vs 0.508 from raw visual
distance. Clustering the 10 taste vectors into personas and routing each annotator to
their persona, **3 personas reach 0.719** (≈half the personalisation gain) with a
handful of models (Fig. 6); the clusters are partly interpretable — a harmony/polish
mainstream and an idiosyncratic minority.

![Fig 4](figures/fig4_personas.png)
*Figure 4. Own taste > consensus > someone else's.*

![Fig 5](figures/fig5_cross_matrix.png)
*Figure 5. Cross-taste matrix; the bright diagonal is personal taste.*

![Fig 6](figures/fig6_mixture.png)
*Figure 6. A few personas recover much of personalisation.*

---

## 8. FashionGraph: the frozen eye in a system

*(prose to finalise)* The same lesson — scaffolding, not retraining — drives the system.
FashionGraph gives graph nodes visual **mirror-node** prototypes and matches an outfit
photo image-to-image against ~2,200 labelled runway looks (11 houses), then traverses
the symbolic graph for lineage. With **zero training**, cross-collection designer
recognition (entire collections held out) reaches **top-1 ≈ 0.41** (~4.6× random). The
system wraps this in a router over three modes, a self-growing ReAct agent, and an
infinite-canvas UI; §7's findings feed back as a *persona-aware, context-conditional*
stylist and a polarising-look flag. *(Internal harness numbers — KG-vs-RAG, LLM-judge,
fine-tune A/B — reported in the appendix, not as claims.)*

**Tables.** Table 2 (what predicts preference: confounds 0.573 / VLM 0.535 / concepts
0.599 / frozen 0.684 / ceiling 0.732), Table 3 (context easy/hard vs 0.500), Table 4
(cross 0.606 / consensus 0.675 / personas 0.719 / personalised 0.763).

---

## 9. Limitations and conclusion

*(prose to finalise)* Surrey is small (1,064), dated (2014), confound-poor by
construction, so the clean floor does not license the claim on real runway imagery — a
confound-controlled runway benchmark is future work. Only 10 annotators, so persona
clusters are small; rung-1 context pairs are partly recognition; the Vogue imagery is
research-only and the book corpus copyrighted. The frozen eye captures a low-rank, real
slice of taste that is context-conditional and structured by disagreement, and the same
encoder — scaffolded by a fashion graph — reads designer lineage without training. Not
good lighting; but not a single taste either. Future work: a confound-controlled runway
minimal-pair benchmark; few-shot persona assignment; a richer supervised interpretability
probe; the generative head.

---

*Reproducibility.* All §4–§7 numbers are emitted by `experiments/` scripts into
`experiments/out/*_results.json`; figures by `make_figures.py`; bibliography and
artifacts in `SOURCES.md`; full structure in `PAPER_OUTLINE.md`.
