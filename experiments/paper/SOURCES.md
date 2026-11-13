# FashionGraph — Sources, References, and Artifacts

Consolidated bibliography for the paper: every dataset, paper, model/tool we drew
on, and everything we built ourselves. Status column: **used** (in the shipped
system or experiments), **referenced** (cited for positioning / planned), or
**created** (our artifact). Verify each citation against the primary source before
final submission.

---

## 1. Datasets

### 1.1 Used

| Dataset | Cite / source | Role | Notes |
|---|---|---|---|
| **Surrey "Aesthetics Based on Fashion Images"** | Gaur & Mikolajczyk, ICPR 2014 · `kahlan.eps.surrey.ac.uk/featurespace/fashion` | The taste study (§6) and the aesthetic scorer | 1,064 looks, 120 configs (body-shape × top × bottom), **~70k pairwise "which looks better" judgments from 10 annotators**. Unique: fashion + pairwise + *per-annotator*. Small, dated (2014). |
| **Fashion Product Images (small)** | Param Aggarwal, Kaggle `paramaggarwal/fashion-product-images-dataset` | KG attributes; **context-conditional benchmark** (§6.4) | ~44k images + `styles.csv` (gender, category, articleType, baseColour, **season**, **usage**, year). `usage`/`season` are our context ground truth. |
| **Vogue Runway (self-collected)** | Vogue Runway (vogue.com/fashion-shows) | Runway visual index, mirror nodes, VLM captions, grounding eval | **~2,221 labelled looks, 11 houses** (Bottega, Céline, Gucci, Balenciaga, Prada, Marni, Jacquemus, McQueen, Rick Owens, Loewe, Acne). **Research/thesis use only — not redistributable.** |
| **neuralwork/fashion-style-instruct** | HuggingFace, MIT | LLM instruction-tuning seed | 3.2k styling triples (body type + style / event / outfit). |
| **Wikipedia fashion corpus** | Wikipedia (curated page list) | RAG + KG domain knowledge | Houses, designers, eras, garments, fabrics. |
| **Domain-text corpus (books/criticism)** | User's fashion books (14 PDFs) + Project Gutenberg + *Fashion Studies Journal* articles + fashion-blog set | ~775k-word voice corpus (fine-tune) + KG/RAG | Books are **copyrighted — private research training only, not redistributable**; FSJ © all-rights-reserved (research use). OCR-recovered scans via PyMuPDF+Tesseract. |

### 1.2 Referenced / planned (not central to results)

| Dataset | Source | Intended role |
|---|---|---|
| **AADB — Aesthetics & Attributes Database** | Kong et al., ECCV 2016 | 11 interpretable aesthetic attributes → explainable taste (recommended next) |
| **AVA — Aesthetic Visual Analysis** | Murray et al., CVPR 2012 | ~250k crowd-rated images; general compositional-beauty prior (present in `data/raw/ava-aesthetics`) |
| **TAD66K** | He et al., 2022 | Theme-aware aesthetics (present in `data/raw/tad66k`) |
| **Polyvore / Polyvore-Outfits** | Han et al. 2017 / Vasileva et al. 2018 | Outfit compatibility; future FITB eval (present in `data/raw`) |
| **LAION aesthetic predictor** | `christophschuhmann/improved-aesthetic-predictor` | Pretrained CLIP aesthetic prior (drop-in) |
| **Marqo/fashion200k** | HuggingFace, Apache-2.0 | Product-description language |
| **H&M Personalized Fashion Rec.** | Kaggle competition | Temporal / co-occurrence signal (not pulled) |
| **Myntra / Women's E-Comm Reviews** | Kaggle | KG breadth; customer-voice RAG |
| **text2fabric / DTD** | Deschaintre et al. / VGG | Fabric-texture mirror nodes (parked) |
| **WikiArt / architecture styles** | `huggan/wikiart` / Kaggle | Cross-domain aesthetic enrichment (evocative references) |

### 1.3 Newer taste datasets surveyed (Surrey alternatives — §related work)

| Dataset | Cite | Why relevant / status |
|---|---|---|
| **AesRec** | arXiv:2602.03416 (2026) | VLM-scored outfit aesthetics on 8 dims over POG/Taobao; we **reuse its taxonomy** (§6.3) and show it underperforms a linear frozen critic. Availability: not confirmed public. |
| **WEAR / GPT-4V fashion aesthetic** | arXiv:2410.23730, SIGGRAPH Asia 2024 | Largest Surrey-analog: pairwise "suits the wearer," **132,905** annotations, hundreds of annotators. Likely not public. |
| **Fashionpedia-Taste** | arXiv:2305.02307 (2023) | Per-subject *why* a look is liked (attributes/attention/captions + rater traits). Closest to our disagreement angle. Access on request. |
| **Fashionability-editing** | arXiv:2412.18421 (2024) | 180,548 pairwise comparisons across 5 named aesthetic dimensions. |
| **PARA / FLICKR-AES** | Yang et al. 2022 / Ren et al. 2017 | Personalized *general-image* aesthetics with per-user ratings — methodological twin for our personas (§6.5–6.6). |

---

## 2. Papers and references

### 2.1 Surveys (positioning the contribution)
- **Fashion Meets Computer Vision: A Survey** — arXiv:2003.13988 (ACM CSUR 2021). Four tasks: detection / analysis / synthesis / recommendation.
- **A Review of Modern Fashion Recommender Systems** — arXiv:2202.02757.
- **Study of AI-Driven Fashion Recommender Systems** — Springer SN CS 2023 ("in fashion, *compatibility* not similarity is critical; fashion is subjective, cultural").
- **Fashion Recommendation Systems, Models and Methods** — Informatics 2021 (MDPI). Filtering taxonomy: collaborative / content / hybrid / **knowledge-based** (our under-used slot).
- **Fashion RS: From Single Items to Outfits** — IJCEDS 2025 (personalization / compatibility / context / special incl. **body-shape**).
- **Computer Vision for Fashion: A Systematic Review** — Information 2026 (MDPI, PRISMA). Names data scarcity, compute constraints, **transparency** as open challenges.
- **Artificial Intelligence in Fashion** — Evangelista, POLITesi MSc thesis 2020 (structural precedent for a fashion-AI Master's thesis).
- **Exploring AI in Fashion: Aesthetics, Personalization, Virtual Try-On, Forecasting** — Khalid & Gong, arXiv:2101.08301 (v2 2026, *Multimedia Systems*). Closest positioning survey to our aesthetics + personalization + trend scope; dataset/metric catalog; names cross-domain dependencies.

### 2.2 Primary methods (what the system builds on)
- **Fashion-RAG — Multimodal Fashion Image Editing via Retrieval-Augmented Generation** — Sanguigni, Morelli, Cornia, Cucchiara, arXiv:2504.14011 (2025). Retrieve garments from a text spec → textual-inversion into Stable Diffusion → generate. The blueprint for our deferred generative head; reuses our existing retrieval index.
- **Farfetch — Enriching a Fashion KG from Product Descriptions** — arXiv:2206.01087. NER + entity linking under a fixed ontology → `fg/kg/`.
- **FashionKLIP** — ACL 2023. Multimodal conceptual-KG alignment for VLP (adapted lightly; embedder-alignment option).
- **FashionCLIP** — Chia et al. 2022 (fashion-tuned CLIP).
- **Marqo-FashionSigLIP** — Marqo (2024), via OpenCLIP. Our frozen vision embedder.
- **CLIP** — Radford et al., ICML 2021 (shared image-text space).
- **SigLIP** — Zhai et al., ICCV 2023 (sigmoid contrastive pretraining).

### 2.3 Multimodal knowledge graphs (the system's novelty framing)
- **Knowledge Graphs Meet Multi-Modal Learning (KG4MM ↔ MM4KG)** — arXiv:2402.05391.
- **Annotation-free MMKG construction** — arXiv:2503.12972 (justifies VLM edge extraction).
- **MR-MKG** — arXiv:2406.02030 (relation-graph attention + cross-modal alignment — blueprint for future alignment).
- **MMGraphRAG** — arXiv:2507.20804; **MMKG-enhanced RAG** — arXiv:2508.05318.
- **MMKG survey** — arXiv:2202.05786; **What-is-a-MMKG** ("mirror node" terminology); repo `zjukg/KG-MM-Survey`.

### 2.4 Machine-taste study (methods and claims in §6)
- **Bradley & Terry (1952)** — pairwise comparison / rank model (our utility head).
- **Fine-Tuning can Distort Pretrained Features** — Kumar et al., ICLR 2022 (why we keep the encoder frozen; the Track-B negative).
- **Hasler & Süsstrunk (2003)** — measuring colourfulness (a confound feature).
- **AesRec** — arXiv:2602.03416 (VLM-scored aesthetic taxonomy; §6.3 comparison).
- **PARA / FLICKR-AES** — personalized aesthetics (personas framing, §6.5–6.6).
- **LLM Council methodology** — Karpathy (multi-advisor + peer review + chairman), used to design experiments and this paper's structure.

---

## 3. Models and tools

**Vision** — Marqo-FashionSigLIP (frozen embedder, OpenCLIP); Qwen2.5-VL-7B (VLM look review + dimension scoring, via Ollama); SegFormer-b3-clothes (parsing, optional).
**Language** — Qwen2.5-7B-Instruct (agent brain, Ollama); Qwen2.5-3B (LoRA fine-tune target); MLX-LM (LoRA on Apple Silicon); provider-agnostic `chat()` seam.
**Retrieval / graph** — ChromaDB (RAG, Reciprocal Rank Fusion); SQLite (triple store); NetworkX (graph algorithms).
**Agent / ingestion** — ReAct loop; DuckDuckGo via `ddgs` (web search, no key); trafilatura → selectolax → regex (extraction); PyMuPDF + Tesseract (OCR).
**Serving / UI** — FastAPI (`/agent`, `/analyze`, `/compose`); React + Vite bespoke infinite canvas; Docker.
**Analysis** — NumPy, Pillow, matplotlib (figures); pandoc + LibreOffice (docx).
**Compute** — Apple-Silicon M4 (MLX/MPS) + free Colab GPUs.

---

## 4. Artifacts we created

### 4.1 System
- **Knowledge graph** — ~3,200 triples / ~2,400 entities across designers, houses, materials, silhouettes, eras, aesthetics, cities; **fabric layer** (29 fabrics × properties, +270 edges); entity resolution; multi-hop reasoning; one-shot link prediction.
- **Multimodal grounding** — runway visual index (2,221 imgs), per-node visual **mirror nodes**, VLM-extracted image-grounded edges, `runway_captions.jsonl`.
- **Fashion-LLM adaptation** — LoRA fine-tune (Qwen2.5-3B) on **3,070 instruction pairs manufactured from the KG** + a **~775k-word** domain corpus; served with zero upstream change.
- **Agentic layer** — ReAct agent (KG + web tools, citations) that self-grows KG+RAG from what it reads.
- **Atelier interface** — React infinite canvas: typed cards, sketch/text/upload, connect-to-group + single-call compose, refine-in-place, persistence, streaming agent sprite.
- **Serving** — FastAPI single-origin app + Docker.

### 4.2 Evaluations and the taste study (this work)
- **Grounding eval** — cross-collection designer top-k (honest by-collection split): top-1 ≈ 0.41, ~4.6× random.
- **Protocol and audit** (`taste_core.py`, `audit_checks.py`) — base-photo-disjoint split, converged solver, leave-one-out ceiling 0.676; audit of the v1 artefacts.
- **Confound floor** (`confound_baseline.py`) — 10 photo statistics, 0.551; with 4 aesthetic-model scores 0.580.
- **Taste ladder, encoder zoo, personalisation, cold start** (`taste_v2.py`, `embed_surrey.py`, `embed_zoo.py`) — frozen head 0.645, counterfactual factorisation 0.654; taste field rank 3 0.704; population prior.
- **VLM judge** (`vlm_judge.py`) — Qwen2.5-VL-7B pairwise in both orders: position bias, order-averaged log-probabilities 0.586 / 0.672.
- **Named taste directions** (`name_directions.py`, `name_directions_check.py`) — 1,295 KG concepts; 10 concepts carry 71% of the signal; names checked against Surrey labels.
- **Context benchmark v2** (`context_v2.py`) — **4,200 counterbalanced quadruples** (our dataset artifact), text prior exactly 0.5; pair 0.847, group 0.465.
- **Polarisation** (`polarisation.py`) — panel-split AUROC 0.635 on unseen photos.
- **Figures + paper** — `make_figures.py` (7 figures), `RESULTS_V2.md`, `PAPER.md`/`PAPER.docx`, this `SOURCES.md`.

### 4.3 Planning / design documents (repo)
- `docs/THESIS_RELATED_WORK.md`, `docs/NOVEL_IDEAS.md`, `docs/REBUILD_PLAN.md`, `docs/PHASE5_PLAN.md`, `data/DATASETS.md`, `graphify-out/` (code knowledge graph).

---

*All experimental numbers are reproducible from `experiments/` scripts and
`experiments/out/*_results.json`. Dataset licences vary — verify per-source terms
before any redistribution; Vogue runway imagery and the fashion-book corpus are
research-only and must not be redistributed.*
