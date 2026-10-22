# FashionGraph — Paper & Thesis Structure (council verdict)

Determined by a 5-advisor LLM council (venue reviewer · thesis advisor · systems/HCI
author · contrarian · narrative specialist). This is the working blueprint we edit
section by section. Two deliverables share one spine: a **Master's thesis** (all
chapters) and an **extractable paper** (the taste study + a compressed system
section).

---

## 0. The decision

**Framing (unanimous).** The rigorous, publishable science is the **machine-taste
study**; the **system** is the engineering artifact and deployment context. For the
*paper*, lead with taste and compress the system to one section; for the *thesis*,
keep both as full chapters. Only the **designer-recognition 0.41 (~4.6× random,
zero-training, honest split)** is a defensible hard system metric — the KG-vs-RAG
(+38%), LLM-judge (63%), and fine-tune (68%) numbers move to a clearly-labelled
internal appendix, not the claims.

**The throughline (the spine that unifies both halves):**
> A frozen fashion encoder is a powerful but *incomplete* perceiver: it reads
> surfaces brilliantly yet is blind to two things fashion is actually made of —
> **relational meaning** and **subjective taste**. Both gaps close not through more
> training but through the right external scaffolding: a **knowledge graph** for
> structure, and **personas / context** for taste.

**Guiding question (opening hook):** *"Does the machine have taste, or just good
lighting?"* — posed early, answered across the taste experiments, and mirrored by the
structural-blindness story of the system.

**One-sentence contribution:** *A frozen multimodal encoder captures a low-rank but
real slice of fashion taste — best modelled as context-conditional, structured
disagreement, not a scalar — and grounding that same frozen encoder in a symbolic
fashion knowledge graph yields zero-shot designer recognition at ~4.6× chance without
training.*

---

## 1. THESIS structure (primary document)

**Front matter** — Title · Abstract (one paragraph system, one paragraph study) ·
Sommario (IT) · TOC · List of Figures · List of Tables · Acknowledgements.

**Ch. 1 — Introduction.** The frozen eye and its two blindnesses (structure, taste);
motivation; **research questions** (RQ1 image→graph grounding; RQ2 can a frozen
encoder carry taste, and where does it fail?); **explicit contributions list** (the
system; a released context-conditional benchmark; six taste findings incl. negatives);
thesis roadmap.

**Ch. 2 — Background & Related Work.** Fashion CV & recommender-system surveys (the
KG-reasoning gap); primary methods (Farfetch NER+EL, FashionKLIP, FashionCLIP,
Marqo-FashionSigLIP); MMKG literature (KG4MM↔MM4KG, mirror nodes, MR-MKG, MMGraphRAG);
computational aesthetics & taste (Surrey/Gaur-2014, AesRec, PARA/FLICKR-AES,
Bradley-Terry, Kumar-2022 feature distortion). Ends with the positioning statement.

**Ch. 3 — FashionGraph: System Design** *(methodology, part A)*. Architecture (router
· Fusion Context · Output Contract); symbolic KG (~3,200 triples, entity resolution,
multi-hop, fabric layer); **multimodal grounding** — mirror nodes + runway image→graph
(the core system idea); frozen FashionSigLIP; VLM reviewer; RAG; LoRA LLM; ReAct
self-growing agent; three modes; Atelier canvas UI. *Figs: architecture, grounding,
UI.*

**Ch. 4 — System Evaluation** *(results, part A)*. Cross-collection designer
recognition top-1 ≈ 0.41 (~4.6× random, zero-training, bootstrap CI); qualitative
walkthroughs of the three modes. Internal harness numbers noted as such. *Table 1.*

**Ch. 5 — Machine Taste: Study Design** *(methodology, part B)*. Surrey (1,064 looks,
~70k judgments, 10 annotators); frozen-encoder Bradley-Terry protocol; image-disjoint
splits; chance 0.537 / honest ceiling 0.732; the **released context-conditional
minimal-pair benchmark** (construction + card); the six-experiment design.

**Ch. 6 — Machine Taste: Results** *(results, part B; the scientific core)*.
- 6.1 Confound floor — photo quality is not taste (Exp 1). *Fig 1 ladder.*
- 6.2 Frozen critic, low-rank (Exp 2) + the encoder-fine-tune negative. *Fig 2.*
- 6.3 Taste is largely tacit (Exp 3): concepts 0.599, VLM rubric 0.535 *(negative)*,
  dims-in-frozen R². *Fig 7.*
- 6.4 Taste is context-conditional (Exp 4): scalar 0.500 vs encoder 0.88/0.64. *Fig 3.*
- 6.5 Taste as structured disagreement (Exp 5): 0.763 > 0.675 > 0.606; polariser AUC
  0.696. *Figs 4–5.*
- 6.6 A mixture of tastes (Exp 6): 3 personas 0.719. *Fig 6.*
  *(Tables 2–4. Honest negatives kept in-line.)*

**Ch. 7 — Discussion.** How the study bounds the system's taste claims; perception ≠
meaning ≠ taste; scaffolding beats retraining; **design implications** (a persona-aware,
context-conditional stylist; disagreement-as-signal; the polarising-look detector).

**Ch. 8 — Limitations, Ethics & Licensing.** Surrey size/age/confound-poverty; 10
annotators; rung-1 recognition caveat; **scraped Vogue imagery (research-only)** and
**copyrighted book corpus (private research)**; annotator subjectivity; reproducibility.

**Ch. 9 — Conclusion & Future Work.** Answer the RQs; restate contributions;
confound-controlled runway benchmark, few-shot persona assignment, richer
interpretability probe, generative head.

**Back matter** — Bibliography · Appendices (benchmark datasheet, prompts, internal
harness numbers, extra tables).

---

## 2. PAPER structure (extractable ~8 pages)

Taste-first; the system is one applied section that cashes out exactly one claim.

1. **Introduction** — "taste or good lighting?"; four claims (confound floor,
   context-conditionality, structured disagreement, personas); system as motivation.
2. **Related Work** — computational aesthetics, Bradley-Terry, Kumar-2022, AesRec;
   one paragraph on KG4MM↔MM4KG forward-referencing §7.
3. **Setup** — Surrey, frozen encoder, image-disjoint, chance/ceiling, benchmark.
4. **How much taste lives in a frozen encoder?** — Exp 1 + Exp 2 + fine-tune negative.
5. **What is legible?** — Exp 3 (rubric 0.535 as the surprising negative; R²).
6. **Taste is context-conditional** — Exp 4 minimal-pair benchmark (core).
7. **Taste is structured disagreement** — Exp 5 + Exp 6.
8. **FashionGraph: taste in a system** — one tight section; the 0.41 result; Atelier.
9. **Limitations & Conclusion** — negatives as findings.

*Demote to appendix in the paper:* LoRA, RAG/RRF, the agent, the UI beyond one figure,
the three business modes, and the internal harness metrics.

---

## 3. Experiment → section → asset map

| # | Experiment | Thesis §  | Paper § | Figure | Table |
|---|---|---|---|---|---|
| — | System / designer recognition | 4 | 8 | architecture+UI | 1 |
| 1 | Confound floor 0.573 | 6.1 | 4 | Fig 1 (ladder) | 2 |
| 2 | Frozen critic 0.684, low-rank | 6.2 | 4 | Fig 2 (PCA) | 2 |
| 3 | Concepts 0.599 / VLM 0.535 / R² | 6.3 | 5 | Fig 7 (R²) | 2 |
| 4 | Context-conditional 0.88 / 0.64 | 6.4 | 6 | Fig 3 (context) | 3 |
| 5 | Personas 0.763 / AUC 0.696 | 6.5 | 7 | Figs 4–5 | 4 |
| 6 | Mixture 3 personas 0.719 | 6.6 | 7 | Fig 6 | 4 |

---

## 4. Editing plan (how we'll proceed)

Work top-down, one section at a time, `PAPER.md` as source of truth → regenerate
`PAPER.docx` via `build_docx.sh`. Order: (1) lock framing + abstract + intro; (2)
setup + related work (needs bibliography from `SOURCES.md`); (3) the six results
sections (facts already fixed, prose to write); (4) system section; (5) discussion +
limitations + ethics; (6) polish, figure captions, references.

**Open questions to settle before drafting prose:**
1. Primary target — thesis first, or paper first? (Recommend: thesis as the container,
   paper extracted from it.)
2. Do we invest in strengthening any soft system metric (KG-vs-RAG etc.) to promote it
   into the claims, or leave all as appendix?
3. Title — working options: *"The Frozen Eye"* / *"Does the Machine Have Taste, or Just
   Good Lighting?"* / a formal system title.
