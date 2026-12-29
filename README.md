<div align="center">

# FashionGraph

### A knowledge-graph-native AI creative director for fashion

*One brain that sees a garment, reasons about it through a structured fashion knowledge graph, and speaks the language of designers — across B2B trend intelligence, indie brand-building, and personal styling.*

![status](https://img.shields.io/badge/status-research%20preview-8A2BE2)
![python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![compute](https://img.shields.io/badge/compute-Apple%20Silicon%20(MLX)%20%2B%20Colab-black)
![license](https://img.shields.io/badge/license-research-lightgrey)

</div>

---

## Why FashionGraph

Most fashion AI is either a **symbolic knowledge graph** (relations mined from text, blind to images) or a **vision model** (embeddings with no relational memory). FashionGraph joins them: nodes carry both **relational facts** *and* **visual prototypes**, so the system can **ground an outfit photo in the graph** and **reason with both modalities at once**.

That fusion is the thesis. In practice it means the assistant doesn't just say *"this is a beige coat"* — it says *"this reads quiet-luxury, nearest to The Row and late-Phoebe-Philo Céline; the intrecciato-adjacent leatherwork traces to Bottega; here's how to push it further."*

---

## What it does

FashionGraph operates as a single **creative-director brain** with three modes that share the same reasoning core:

| Mode | Audience | Core capabilities |
|------|----------|-------------------|
| **Personal Stylist** | Consumers | Look review from a photo, designer-lineage grounding, styling recommendations, look-boards & mood-boards, lookbooks |
| **Brand Bootstrapper** | Indie designers | Build a brand from scratch through a guided interview → Brand DNA, positioning, first collection direction |
| **B2B Intelligence** | Brands & buyers | Trend analysis, Brand-DNA extraction, collection & pattern direction, competitive lineage maps |

All three are **capabilities plugged into one router**, not separate apps — the same knowledge graph, retrieval, and vision stack serve every mode.

---

## Architecture

FashionGraph is an **agent-with-tools**, not a rigid pipeline. A router classifies intent and activates capabilities, each of which reasons over a shared **Fusion Context**.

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

**Core components**

- **`FashionRouter`** — an LLM intent classifier (analyze / design / pattern / bootstrap / style / full-cycle) that activates only the capabilities a request needs.
- **`ContextBuilder` → `FusionContext`** — fuses **KG facts (precise, relational, traceable)** *first*, then **RAG passages**, plus session **memory**. Visual and trend signals plug into the same seam.
- **`OutputContract`** — one policy object controls depth (*surface / detailed / expert*) × format (*chat / report / canvas*), so the same reasoning renders correctly for a consumer or a buyer.
- **Graceful degradation everywhere** — every heavy component (embedder, KG, RAG, VLM) is optional; the system runs, just with less grounding, if one is missing.

---

## The knowledge graph (the spine)

A local, zero-dependency **SQLite triple store** with an explicit ontology. The schema is deliberately small, because a constrained schema is what keeps LLM-assisted extraction reliable (NER + entity linking, after the Farfetch approach). Full commands are in [`KG_README.md`](KG_README.md).

- **~22k triples, 13 classes, 25 typed relations.** The graph covers houses, designers, people, runway collections, garments, materials, silhouettes, styles, eras and places. It is grown from Wikipedia and book text, Wikidata, runway imagery and open datasets (Fashionpedia, a product catalogue, Visuelle 2.0, RichWear).
- **Ontology enforcement.** Every triple is type-checked against the schema. Vague relations are resolved by their type pair, and off-domain entities are filtered out.
- **Entity resolution and repair.** Canonical keys with alias merging (Christian Dior / Dior Homme → *dior*; YSL → *saint laurent*), separation of persons from houses, and curated designer tenures from Wikidata.
- **Reasoning.** Multi-hop paths ("how are Céline and Dior connected?"), rule-based inference (successor-of, signatures, eras) and a NetworkX view.
- **RDF / SPARQL export.** Turtle and TriG with one named graph per source, and a SPARQL runner.
- **Evaluation.** Question answering on 34 held-out questions reaches F1 0.85. Link prediction with TransE / DistMult reaches MRR 0.18, against 0.11 for a popularity baseline.

---

## Multimodal grounding

The graph is not only text. Every designer or house node can carry a **visual prototype** (a "mirror node"): the mean FashionSigLIP embedding of that house's runway looks. Behind it sits a runway archive of **~90k looks from 22 houses (1991–2026)**.

A user's outfit photo is matched **image-to-image against real collections**, and the graph is then traversed from the matched houses for lineage. This turns *"reads minimalist"* into *"nearest to Marni and Rick Owens; lineage traces to Margiela deconstruction."* A linear designer head recognises the house of an unseen look at **top-1 0.66 over 22 houses** (held-out house-years; chance 0.045) and estimates its era to within about 2.4 years. This is the **KG4MM ↔ MM4KG** duality applied to fashion: the KG grounds the stylist, and runway images extend the KG.

---

## Vision stack

- **Marqo-FashionSigLIP** embedder (shared image/text space, strong fashion retrieval) via OpenCLIP, kept **frozen**.
- **Styling detectors** — 344 linear probes and zero-shot detectors: 24 stylist techniques, 260 garment details and 60 styling moves (Fashionpedia AUROC 0.90–0.93 for the labelled ones).
- **Taste head** — a Bradley-Terry head over frozen embeddings, trained on Surrey pairwise judgments plus follower-matched Chictopia street pairs. The body-shape subspace is projected out so that it never ranks bodies. Its strengths and limits are measured in the paper (see *Research* below): strong in domain, transfers between studio and street, and needs a person's own votes for personal taste.
- **VLM look review** — Qwen2.5-VL reads the actual photo (garments, textures, gender presentation) rather than hallucinating from a caption.
- **Runway grounding index** and **designer / era head** — the image↔image bridge described above.
- **Aesthetic-movement matcher** — projects looks onto art and architecture movements for interpretable lineage.

---

## Language, retrieval & fine-tuning

- **RAG** over ChromaDB with **Reciprocal Rank Fusion**, fused with KG facts (structured grounding leads, passages support).
- **Provider-agnostic LLM interface** — local (Ollama / MLX) or API backends behind one `chat()`/`complete()` seam, with native multimodal message support.
- **Fashion-LLM domain adaptation.** A full fine-tuning data pipeline was built and the stylist model was LoRA-adapted for on-domain voice and reasoning:
  - **~775k-word domain corpus** — fashion-history and theory books, museum catalogues (OCR-recovered from scans), *Fashion Studies Journal* criticism, and a fashion-blog dataset, cleaned and chunked.
  - **3,000+ instruction pairs** — *manufactured from the knowledge graph itself* (triples → Q/A, multi-hop paths → "how are X and Y connected", fabric ontology → material Q/A), plus VLM runway captions and a styling-instruct seed. Grounded and deterministic — no hallucinated training facts.
  - Trained via **MLX-LM LoRA on Apple Silicon** (val loss roughly halved on held-out styling prompts), served through the existing LLM interface with **zero upstream code changes**. Facts remain with RAG/KG at inference — the fine-tune is the *fluency/behaviour* layer, not a fact store.

---

## Agentic layer — tools & self-growing knowledge

The KG and RAG are static snapshots; the agent makes the system *live*.

- **Autonomous ReAct agent** — the model decides, mid-reasoning, when it needs a tool: the **knowledge graph** for established relational facts, or **live web search** (DuckDuckGo, no API key) for anything current or unknown (who holds a role *now*, latest collections, prices, trends). A bounded Thought → Action → Observation loop, backend-agnostic (works on local Ollama, MLX, or an API), with inline **source citations**.
- **Self-feeding knowledge ("eats data").** After answering, the agent folds what it just read back into its own memory — page text is chunked, **extracted into KG triples** and **indexed into RAG** through the *exact same* pipeline used for books and Wikipedia. The knowledge base grows with use.
- **One ingestion pipeline, many mouths.** Books, Wikipedia, styling datasets, and live web all flow through one source registry → the same `extract_triples` + RAG indexer. Adding a corpus (e.g. a shelf of fashion-history books, ~800k words) is a one-line source registration that feeds **both** the graph and retrieval.

```mermaid
flowchart LR
    Q[Question] --> A{Agent · ReAct}
    A -->|knows it| ANS[Answer + citations]
    A -->|unsure| KG[(KG lookup)]
    A -->|current/unknown| WEB[Web search]
    KG --> ANS
    WEB --> ANS
    WEB -.->|after answering| GROW[extract → KG + index → RAG]
    GROW -.-> KG
```

---

## Results

**Peer-reviewable results** — these are reported in the paper, and the scripts are listed in [`experiments/README.md`](experiments/README.md):

| Evaluation | Result |
|---|---|
| **Taste head** on held-out Surrey votes (base-photo-disjoint splits) | **0.636** against 0.673 for nine annotators predicting the tenth on the same pairs |
| **Studio ↔ street transfer** | a head trained only on street posts predicts Surrey votes at 0.59–0.61, worth ≈45 of a new annotator's votes |
| **Styling vocabulary** (Fashionpedia, linear probes) | AUROC 0.90 (24 techniques), 0.93 (260 details) |
| **Occasion from the image** (counterbalanced benchmark) | pair score 0.85; an image-blind prior scores exactly 0.50 |
| **Designer recognition** (22 houses, held-out house-years) | top-1 0.66 (chance 0.045) |

**Internal system metrics.** The figures below come from earlier development harnesses. They were not re-audited for the paper, so treat them as indicative only:

| Evaluation | Result |
|---|---|
| KG-grounded vs. RAG-only answers (fact coverage) | +38% verifiable, correctly attributed facts |
| Blind LLM-judge preference (KG-grounded vs. ungrounded, position-debiased) | KG-grounded preferred in ~63% of comparisons |
| Fashion-LLM fine-tune (blind A/B vs. base) | preferred in ~68% of prompts |

---

## Research — *The Frozen Eye* (paper)

*The Frozen Eye: Auditing a Fashion Encoder's Sense of Style, Component by Component*. The source is in [`experiments/paper/arxiv/`](experiments/paper/arxiv/), and the reproduction guide is [`experiments/README.md`](experiments/README.md).

The paper audits a frozen Marqo-FashionSigLIP encoder against five components of a stylist's sense of style: vocabulary, shared preference, occasion, body, and person. Main findings:

- It has the general part: it names details, reads the occasion, and its general preference transfers between a studio panel and a street crowd.
- What suits a body is an interaction that additive models miss.
- A person's own taste has to be elicited, as in a stylist's consultation.

Earlier numbers on this page (0.684 / 0.732 / 0.88 / 0.763) came from a leaky first protocol and are superseded by the paper.

---

## The shop — from a runway look to garments you can buy

FashionGraph reads the live database of [FashionDealRadar](docs/SHOP.md) (63,579 garments from 34 shops) and dresses you from it:

- **Shop a photo or a house** — "an outfit like Prada for 600" takes a real Prada look, reads it slot by slot and finds the closest pieces from other labels within the budget.
- **Build around one piece** — finds a runway look that wears something like it and completes the outfit after it.
- **Search in English or Russian** — brand, garment, colour, gender, budget and discount are understood; the rest goes to the vision–language encoder.
- **Live, never ingested** — prices expire, so products stay out of the graph; a house's lineage card shows its current price range instead.

Per-slot reading finds the right colour in 55% of the first ten products, against 39% for plain nearest-neighbour search. Method, numbers and what did not work: [docs/SHOP.md](docs/SHOP.md).

---

## The interface — *Atelier*, an infinite creative canvas

FashionGraph is not a chat box. The front end (React + Vite) is a bespoke **infinite canvas** the model works *on*, with an ink-black conversational rail alongside — an editorial-couture aesthetic (Bodoni Moda display, a bone-paper grain, a single scarlet accent).

![The Atelier canvas](docs/atelier.png)

Grounded in a multi-perspective UX study (the interaction verdict: *selection is the input, chat is the escape hatch, never a blank canvas*), the canvas is built and working:

- 🎬 **Never-blank start** — mode-tuned provocation cards (Stylist / Designer / Buyer) seed the board; click one to begin.
- 🧩 **Typed cards as objects** — every answer lands as a structured, selectable tearsheet: **styling** with real colour swatches, **trend** with a scored gauge + evidence, **lineage** drawn from the KG's own relations, **brand DNA**, **look review**.
- ✂️ **Create on the canvas** — a toolbar to drop **text notes**, **sketch a silhouette** freehand (the model analyses your drawing), and **upload / drop** photos (which render *and* auto-review).
- 🔗 **Connect & group** — wire objects together with scarlet connection lines; select a group of garments + a note and **compose them into one outfit in a single vision call**.
- 🔁 **Refine in place** — select a card, say *"make it less formal,"* and it regenerates as the same card type (the correction loop).
- 💾 **Persistent** — the whole board (cards, images, sketches, links, chat) survives reloads; drag anything anywhere; auto-focus brings new answers into view.
- 🎨 **Generative head (planned)** — a diffusion/GAN module (SDXL + ControlNet + IP-Adapter direction) to *generate* new garments and looks from a brief or a board.

---

## Tech stack

**Core** — Python 3.10+, PyTorch, Hugging Face, OpenCLIP, SQLite, ChromaDB, NetworkX
**Vision** — Marqo-FashionSigLIP, Qwen2.5-VL, learned aesthetic/movement heads
**LLM** — Ollama / MLX (local) or API; MLX-LM LoRA for fine-tuning
**Serving** — FastAPI (`/agent`, `/analyze`, `/compose`, `/shop/*`)
**Front end** — React + Vite, a bespoke infinite canvas (no framework lock-in), editorial type (Bodoni Moda · Archivo)
**Compute** — Apple Silicon (MLX) for local training/inference, free Colab GPUs for heavier jobs

---

## Run it

**Prerequisites:** Python 3.10+, Node 20+, and [Ollama](https://ollama.com) with the models pulled:

```bash
ollama serve
ollama pull qwen2.5:7b-instruct qwen2.5vl:7b   # brain + vision
```

**One command** (builds the UI, then serves API + UI on one port):

```bash
pip install -e . && pip install fastapi "uvicorn[standard]" python-multipart
./scripts/run.sh          #  → http://localhost:8000
```

**Dev mode** (hot-reload UI on :5173, API on :8000; Vite proxies the API routes):

```bash
uvicorn fg.api.app:app --reload --port 8000        # terminal 1
cd frontend && npm install && npm run dev          # terminal 2  → http://localhost:5173
```

**Docker** (app in a container, Ollama stays on the host for GPU/Metal):

```bash
docker compose up --build   #  → http://localhost:8000
```

## Roadmap

- [x] Knowledge-graph core: extraction, entity resolution, reasoning, link prediction
- [x] Ontology enforcement, dataset-driven growth, RDF/SPARQL export, held-out QA evaluation
- [x] Fabric ontology layer
- [x] RAG + Fusion Context + Output Contract + Memory
- [x] Fashion vision embedder, VLM look review, styling detectors
- [x] Runway visual grounding + multimodal KG (mirror nodes, VLM-extracted edges), designer and era head
- [x] Fashion-LLM data pipeline + LoRA fine-tune
- [x] Book/corpus ingestion into KG + RAG (one source, both stores)
- [x] Autonomous ReAct agent + web search + self-growing knowledge
- [x] FastAPI serving layer — one `/agent` router + `/analyze` + `/compose` (multi-image)
- [x] Infinite-canvas front end (React) — typed cards, sketch/text/upload, connect-to-group, refine-in-place, persistence
- [x] Taste study and paper (*The Frozen Eye*), with a Telegram vote bot for pairwise judgments
- [x] Shop layer over FashionDealRadar: search, outfits within a budget, a house's spirit from other labels
- [ ] Larger rater study: personal taste from a short consultation, and suggesting styling techniques for a given outfit
- [ ] Generative head — diffusion/GAN garment and look synthesis
- [ ] Full-cycle orchestration + deployment

---

## Data & references

The project is built on open datasets, each with heavy preprocessing:
- Surrey fashion aesthetics;
- Fashion144k / Chictopia;
- Fashionpedia;
- Vogue runway (top-15 houses);
- RichWear;
- Visuelle 2.0;
- a fashion product catalogue;
- Wikipedia and Wikidata.

Datasets, embeddings, the KG database and experiment outputs are **not** in the repository. They are downloaded or rebuilt by the scripts (see [`experiments/README.md`](experiments/README.md) and [`KG_README.md`](KG_README.md)), and several of them have research-only licences.

The project draws on the multimodal-knowledge-graph literature (the KG4MM / MM4KG taxonomy, mirror-node MMKG construction, Graph-RAG) and on fashion-specific work (FashionCLIP, Marqo-FashionSigLIP, FashionKLIP, Farfetch NER+EL). The paper's reference list is in [`experiments/paper/arxiv/main.tex`](experiments/paper/arxiv/main.tex).

---

<div align="center">

**FashionGraph** — where the symbolic and the visual finally share a wardrobe.

</div>
