# FashionGraph: A Knowledge-Graph-Native Multimodal System for Fashion Reasoning
### with a study of machine *taste* — confound-controlled, context-conditional, and structured by disagreement

**Draft.** System description follows the shipped implementation (`fg/`, `frontend/`,
`README.md`); every experimental number in §6 is produced by a script in
`experiments/` with results in `experiments/out/*_results.json` and figures by
`make_figures.py`.

---

## Abstract

Fashion AI is usually one of two things: a **symbolic knowledge graph** (relations
mined from text, blind to images) or a **vision model** (embeddings with no
relational memory). **FashionGraph** joins them into a single "creative-director
brain": graph nodes carry both **relational facts** and **visual prototypes**, so
the system grounds an outfit photo *in the graph* and reasons with both modalities
at once. Around this core we build a router over three modes (personal styling,
indie brand-building, B2B trend intelligence), a Fusion-Context retrieval stack, a
domain-adapted LLM, an autonomous self-growing agent, and an infinite-canvas
interface. On a leakage-controlled split, zero-training image→image designer
recognition reaches ~4.6× the random baseline.

We then use the system as a laboratory for a harder question — **does a model have
taste, or just good lighting?** Treating a scalar beauty score as the wrong object,
we show on the Surrey pairwise dataset that (i) photo confounds barely beat chance,
(ii) a *frozen* encoder carries most of the human-agreement signal but it is
low-rank and largely *tacit*, (iii) an explicit VLM aesthetic rubric does *worse*
than a linear read-out, (iv) taste is **context-conditional** — a scalar model is
provably at 0.5 while the encoder reaches 0.88 — and (v) taste is **structured
disagreement**: individual taste is learnable (personalisation beats consensus) and
low-dimensional in a few latent **personas**. Several results are honest negatives.

---

## 1. Introduction

A stylist asked whether an outfit is "good" does not answer with a number. They say
*"great idea, wrong shoes"* or *"breaks the rule but pulls it off."* Taste depends on
**who** judges and **for what**. Two gaps in fashion AI motivate this work.

**A representational gap.** Symbolic fashion knowledge graphs are blind to pixels;
vision encoders have no relational memory. Neither can say *"this reads
quiet-luxury, nearest to The Row and late-Philo Céline; the leatherwork traces to
Bottega."* FashionGraph closes this by giving graph nodes visual prototypes and
grounding photos in the graph (§3–5).

**A construct gap.** The dominant way to model "aesthetics" is a single learned
score trained on averaged human ratings. On photographs that score is easily
confounded with production value, and by construction it is blind to context and to
disagreement between people. §6 replaces the scalar with a confound-controlled,
context-conditional, disagreement-aware account of taste.

**Contributions.** (1) A knowledge-graph-native multimodal fashion system with a
fused KG+vision+RAG+agent core and a working canvas UI (§3). (2) A leakage-controlled
grounding evaluation (§5). (3) A six-experiment study of machine taste with several
publishable positive and negative results (§6).

---

## 2. Related work

**Multimodal knowledge graphs.** FashionGraph instantiates the *KG4MM ↔ MM4KG*
duality: the graph grounds the stylist, and runway images extend the graph
(annotation-free MMKG construction, mirror-node prototypes, Graph-RAG). Fashion-
specific grounding builds on FashionCLIP/FashionKLIP and Farfetch-style NER +
entity-linking for reliable extraction under a constrained ontology.

**Pairwise fashion aesthetics.** The Surrey "Aesthetics Based on Fashion Images"
dataset (2014) remains, to our knowledge, the only public dataset combining
*fashion* images, *pairwise* "which looks better" judgments, and *per-annotator*
votes. Newer efforts trade one away: AesRec (2026) scores outfits with a VLM on 8
professional dimensions validated against averaged experts — the "average the panel,
let a VLM score" paradigm, which controls no confounds and models no disagreement.

**Frozen vs fine-tuned features.** Fine-tuning a pretrained encoder can distort its
features under small data; consistent with this, our own attempt to fine-tune the
encoder for taste failed, so we keep it **frozen** throughout and read only linear
heads off it (§5, §6).

---

## 3. The FashionGraph system

FashionGraph is an **agent-with-tools**, not a rigid pipeline. A router classifies
intent and activates only the capabilities a request needs; each reasons over a
shared **Fusion Context**.

```mermaid
flowchart TB
    U[User: photo / brief / question] --> R[FashionRouter · intent classifier]
    R --> C1[Personal Stylist]
    R --> C2[Brand Bootstrapper]
    R --> C3[B2B Intelligence]
    subgraph FC[Fusion Context]
      KG[(Knowledge Graph)]
      RAG[(RAG · ChromaDB)]
      VIS[Vision · FashionSigLIP + VLM]
      MEM[Memory]
    end
    C1 & C2 & C3 --> FC
    FC --> OUT[Output Contract · surface/detailed/expert × chat/report/canvas]
    OUT --> U
```

**3.1 Modes and router.** Three modes share one reasoning core: **Personal Stylist**
(look review from a photo, designer-lineage grounding, styling, look/mood-boards),
**Brand Bootstrapper** (guided interview → Brand DNA, positioning, first-collection
direction), **B2B Intelligence** (trend analysis, Brand-DNA extraction, collection/
pattern direction, lineage maps). An LLM `FashionRouter` classifies intent
(analyze / design / pattern / bootstrap / style / full-cycle).

**3.2 Fusion Context and Output Contract.** `ContextBuilder` fuses **KG facts first**
(precise, relational, traceable), then **RAG passages**, plus session **memory**; a
single `OutputContract` controls depth (surface / detailed / expert) × format (chat /
report / canvas). Every heavy component is optional — the system degrades gracefully.

**3.3 Knowledge-graph spine.** A local, zero-dependency **SQLite triple store** with a
small fixed ontology (constrained schema → reliable LLM-assisted extraction):
**~2,500–3,200 triples** across designers, houses, materials, silhouettes, eras,
aesthetics, cities, plus a **fabric layer** (29 fabrics × weight/drape/warmth/texture/
season, +270 edges). Entity resolution merges aliases (Christian Dior → *dior*);
multi-hop BFS answers "how are Céline and Dior connected?"; missing edges are filled
by interpretable one-shot in-context link prediction.

**3.4 Multimodal grounding (the novel contribution).** Every designer/aesthetic node
can carry a **visual prototype** ("mirror node") — a mean FashionSigLIP embedding of
that house's runway looks — plus a k-NN index of **~2,200 labelled runway images
across 11 houses**. A user's photo is matched **image-to-image against real
collections**, then the graph is traversed from the matched houses for lineage,
turning *"reads minimalist"* into *"nearest to Marni FW-26 and Rick Owens; lineage
traces to Margiela deconstruction."*

**3.5 Vision stack.** Marqo-FashionSigLIP (shared image/text space) via OpenCLIP; a
**Qwen2.5-VL** look-reviewer that reads the actual photo (garments, textures, wall
text, gender presentation); the runway grounding index; a learned **Bradley-Terry
aesthetic scorer** over frozen embeddings (the subject of §6); an aesthetic-movement
matcher for interpretable lineage.

**3.6 Language, retrieval, fine-tuning.** RAG over ChromaDB with Reciprocal Rank
Fusion, fused with KG facts. A provider-agnostic LLM seam (Ollama / MLX local, or
API). A full fine-tuning pipeline: a **~775k-word** domain corpus (fashion history/
theory books, OCR-recovered catalogues, criticism, a fashion-blog set) and **3,000+
instruction pairs manufactured from the graph itself** (triples → Q/A, multi-hop
paths, fabric ontology), trained via **MLX-LM LoRA on Apple Silicon** (val loss ~halved)
and served with zero upstream changes. Facts stay in RAG/KG; the fine-tune is the
*voice/behaviour* layer, not a fact store.

**3.7 Agentic self-growing layer.** An autonomous **ReAct** agent decides mid-reasoning
when to call the **KG** (established facts) or **live web search** (anything current),
with inline citations. After answering, it folds what it read back into memory — page
text is chunked, **extracted into KG triples**, and **indexed into RAG** through the
same pipeline used for books, so the assistant gets measurably richer with use.

**3.8 The Atelier interface.** The front end (React + Vite) is a bespoke **infinite
canvas** the model works *on*, with an ink-black chat rail — editorial-couture styling.
Grounded in a UX study (*selection is the input, chat is the escape hatch, never a
blank canvas*): mode-tuned starter cards; **typed cards** as selectable tearsheets
(styling with colour swatches, trend with a scored gauge, KG lineage, brand DNA, look
review); on-canvas **text / freehand sketch / photo upload** (auto-reviewed);
**connect-and-group** garments into one outfit in a single vision call; **refine-in-
place**; full **persistence**; a small "couturier" agent sprite that streams progress.

---

## 4. Implementation and serving

Python 3.10+, PyTorch, OpenCLIP, SQLite, ChromaDB, NetworkX; Ollama/MLX or API for the
LLM; FastAPI serving (`/agent`, `/analyze`, `/compose`) that also serves the built UI
single-origin; Docker with Ollama on the host for Metal/GPU. Compute is Apple-Silicon
(MLX) locally plus free Colab for heavier jobs.

---

## 5. System evaluation: multimodal grounding

The headline grounding result uses an **honest, leakage-controlled** split — entire
runway *collections* are held out, so the score reflects cross-season generalisation,
not memorisation.

**Table 1. Grounding and system evaluations (project harnesses).**

| Evaluation | Result |
|---|---|
| **Cross-collection designer recognition** (zero-training, image→image) | **top-1 ≈ 0.41**, top-3 ≈ 0.59, top-5 ≈ 0.65 vs 0.09 random (**~4.6×**) |
| KG-grounded vs RAG-only answers (fact coverage) | ~+38% more verifiable, correctly-attributed facts |
| Blind LLM-judge preference (KG-grounded vs ungrounded, position-debiased) | KG-grounded preferred ~63% |
| Fashion-LLM fine-tune (on-domain fluency, blind A/B vs base) | preferred ~68% |

The designer-recognition number is the rigorously controlled one (bootstrap CI,
n=326 held-out looks); it establishes that the frozen encoder already carries strong,
generalising fashion structure with **zero training** — the premise §6 builds on.

---

## 6. A study of machine taste

Fashion "aesthetics" is usually a single learned score. We argue that is the wrong
object and show it, one experiment at a time, on the **Surrey** pairwise dataset
(1,064 looks; ~70k "which looks better" judgments from **10 annotators**) with the
**frozen** FashionSigLIP encoder. All accuracies are pairwise on an **image-disjoint**
split; a Bradley-Terry utility `u(x)=w·φ(x)`, `P(A≻B)=σ(u(A)−u(B))` is the only thing
ever fit. Chance (majority) is 0.537; the honest ceiling (inter-annotator agreement on
re-judged pairs) is 0.732.

### 6.1 A confound floor — photo quality is not taste
A head on **only** low-level confounds (brightness, sharpness, colourfulness,
resolution, …) reaches **0.573**, barely above chance and far below human agreement.
Preference on Surrey is *semantic*, not production value (Fig. 1).

### 6.2 A frozen-feature critic, and it is low-rank
The *same* head on frozen FashionSigLIP reaches **0.684**, closing ~70% of the
confound→human gap with the encoder untouched. Accuracy peaks at PCA-256 and *drops*
at full 768-d — the taste signal is a compact subspace (Fig. 2).

![Fig 1](figures/fig1_ladder.png)
*Figure 1. What predicts human preference (image-disjoint). Confounds and an explicit
VLM aesthetic scorer barely clear chance; a linear read-out of frozen FashionSigLIP
reaches 0.684, most of the way to human agreement.*

![Fig 2](figures/fig2_pca_sweep.png)
*Figure 2. The taste signal is low-rank (PCA-256 0.684 > full 768-d 0.589).*

### 6.3 What *is* the taste axis? Mostly tacit
Ten zero-shot FashionSigLIP text-concept axes fit a head of **0.599** (explaining only
~24% of the frozen signal). Scoring each look 1–10 on **AesRec's 8 professional
dimensions** with a 7B VLM and fitting the head gives **0.535** — *below* the confound
floor: an explicit rubric is a worse taste predictor than a cheap linear direction. Yet
the encoder *does* linearly encode some of those dimensions (held-out R²): colour and
visual harmony ≈0.55, materiality/craftsmanship ≈0.3, but silhouette ≈0.01 and
wearability <0 (Fig. 7). Some aesthetic concepts live in the representation; taste is
not the ones we can name.

![Fig 7](figures/fig7_dimension_r2.png)
*Figure 7. Which named aesthetic concepts are linearly present in the frozen space.*

### 6.4 Taste is context-conditional — a scalar cannot be
On **minimal pairs** (same image, two occasions; ground truth from dataset labels), a
per-image scalar scores both contexts identically — **0.500 by construction** — while
FashionSigLIP's image-text compatibility reaches **0.880**. On a *hard* near-neighbour
variant (beach vs *warm spring*; formal wedding vs *smart-casual dinner*) it drops to
**0.639**, still well above 0.5: much of the easy score was recognition, but real
fine-grained appropriateness survives (Fig. 3, Table 3).

![Fig 3](figures/fig3_context.png)
*Figure 3. Context-conditional accuracy by axis, easy vs hard; a scalar is stuck at 0.5.*

### 6.5 Taste as structured disagreement — personalisation beats consensus
The 10 annotators agree only ~61% with each other. Fitting a **separate** taste vector
per annotator and cross-testing (Fig. 5), applying your **own** taste reaches **0.763**
— above the crowd ceiling, since one person is more self-consistent than the crowd —
vs **0.606** for someone else's and **0.675** for pooled consensus (Fig. 4). ~48% of
each person's taste lies on a shared axis, ~52% is personal; two annotators are nearly
orthogonal. Companion result: **polarising looks are predictable** — the consensus-
taste margin predicts a split panel with AUC 0.696 vs 0.508 from raw visual distance.

![Fig 4](figures/fig4_personas.png)
*Figure 4. Own taste > consensus > someone else's taste.*

![Fig 5](figures/fig5_cross_matrix.png)
*Figure 5. Cross-taste matrix (train i, test j); the bright diagonal is personal taste.*

### 6.6 A mixture of tastes — a few latent personas
Clustering the 10 taste vectors into K personas and routing each annotator to their
persona, **3 personas reach 0.719** and 4 reach 0.724, vs consensus 0.675 and
personalised 0.763 — a few latent taste-types recover about half the personalisation
gain with a handful of models (Fig. 6). Clusters are stable with §6.5 geometry and
partly interpretable: a *harmony/polish* mainstream and an *idiosyncratic* minority
that correlates with no named dimension.

![Fig 6](figures/fig6_mixture.png)
*Figure 6. A few personas recover much of personalisation.*

**Table 2. What predicts human pairwise preference (image-disjoint).**

| model | accuracy | isolates |
|---|---:|---|
| Chance (majority) | 0.537 | — |
| VLM aesthetic dims (AesRec, 8) | 0.535 | explicit professional rubric |
| Photo confounds only | 0.573 | production value |
| Zero-shot style concepts (10) | 0.599 | nameable style directions |
| **Frozen FashionSigLIP critic** | **0.684** | tacit taste subspace |
| Human agreement (ceiling) | 0.732 | inter-annotator |

**Table 3. Context-conditional (scalar control = 0.500).**

| axis | easy | hard |
|---|---:|---:|
| formality | 0.924 | 0.633 |
| occasion | 0.901 | — |
| season | 0.790 | 0.649 |
| **overall** | **0.880** | **0.639** |

**Table 4. Taste is personal and low-K.**

| model | held-out acc |
|---|---:|
| cross-taste (someone else's) | 0.606 |
| consensus (1 model) | 0.675 |
| mixture, 3 personas | 0.719 |
| mixture, 4 personas | 0.724 |
| personalised (10 models) | 0.763 |

---

## 7. Discussion

**Taste is largely tacit.** The strongest taste signal is not nameable: zero-shot
concepts explain ~24%, an explicit VLM rubric does *worse* than confounds, yet a linear
read-out of the frozen encoder reaches 0.684. Named dimensions are only partly present
and are not what drives preference.

**Against VLM-scored aesthetics.** The prevailing "let a VLM score, average experts"
paradigm here *underperforms* a linear frozen critic and, being a scalar, is
structurally blind to the context (§6.4) and disagreement (§6.5–6.6) effects.

**A system, not just a metric.** These findings feed back into FashionGraph: the
stylist's "sense of a stronger look" should be a *frozen-feature, context-conditional,
persona-aware* head, not a single beauty score — and the polarising-look detector is a
new capability (flagging looks that will divide an audience).

**Honest negatives, reported as results.** Fine-tuning the encoder for taste failed;
the VLM rubric underperforms; the hard context test shows much of the easy 0.88 is
recognition. We keep these in the record.

---

## 8. Limitations

Surrey is small (1,064 looks), dated (2014 styling), and confound-*poor* by
construction, so the clean confound floor does not license the same claim on real
runway imagery — a confound-controlled test there is future work. There are only 10
annotators, so persona clusters are small and their interpretable descriptions rely on
400 VLM-scored looks with weak correlations. Rung-1 context pairs test appropriateness
(partly recognition). Some system-level evaluation numbers in Table 1 (KG-vs-RAG,
LLM-judge, fine-tune A/B) come from the project's own harnesses and, unlike the
designer-recognition and taste numbers, are not the focus of the rigorous analysis here.

---

## 9. Conclusion and future work

FashionGraph shows that fusing a symbolic fashion graph with a frozen multimodal
encoder yields a system that can ground a photo in relational knowledge and reason with
both modalities, with strong zero-training grounding. Used as a laboratory, it reframes
machine *taste* away from a scalar beauty score toward something confound-controlled,
context-conditional, and structured by disagreement — with a coherent chain of positive
and negative results. Next: a confound-controlled minimal-pair benchmark on runway
imagery; few-shot persona assignment for new users; a richer supervised interpretability
probe to name more of the tacit subspace; and the planned generative head (diffusion) to
close the design loop.

---

*Reproducibility.* Every §6 number is emitted by a script in `experiments/`
(`confound_baseline.py`, `frozen_critic.py`, `concept_probe.py`, `build_context_*`/
`eval_context.py`, `taste_personas.py`, `taste_mixture.py`, `score_aesthetic_dims.py`/
`rich_concept_probe.py`) into `experiments/out/*_results.json`; figures by
`make_figures.py`. System components are in `fg/` and `frontend/`.
