<div align="center">

# FashionGraph

### A knowledge-graph-native AI stylist and creative director for fashion

*One brain that sees a garment, reasons about it through a structured fashion knowledge graph, and speaks the language of designers — across personal styling, indie brand-building and B2B trend intelligence.*

<img src="docs/hero.svg" alt="A look on a tailor's form is read through a knowledge graph of houses, designers, places and traits, and comes out as styling, design and trend advice" width="100%">

![status](https://img.shields.io/badge/status-research%20preview-d8371f)
![python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![graph](https://img.shields.io/badge/knowledge%20graph-28k%20triples-7a2a22)
![agent](https://img.shields.io/badge/agent-8%20tools-171818)
![models](https://img.shields.io/badge/models-local%20(Ollama%20%2B%20MLX)-171818)

[What it does](#what-it-does) · [Architecture](#architecture) · [Agent](#the-agent--tools-and-self-growing-knowledge) · [Knowledge graph](#the-knowledge-graph-the-spine) · [Vision](#vision-stack) · [Shop](#from-a-look-to-garments-you-can-buy) · [Interface](#the-interface--an-infinite-creative-canvas) · [Results](#results) · [Run it](#run-it)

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
| **Personal Stylist** | Consumers | Look review from a photo, designer-lineage grounding, styling recommendations, "what goes with this", outfits from real garments within a budget, mood boards |
| **Brand Bootstrapper** | Indie designers | Builds a brand from scratch through a guided interview → Brand DNA, positioning, first collection direction |
| **B2B Intelligence** | Brands & buyers | Trend analysis with evidence for and against, sales forecast for a new product, Brand-DNA extraction, lineage of houses and designers |

All three are **capabilities plugged into one system**, not separate apps — the same knowledge graph, retrieval, vision stack and agent serve every mode.

### In the app

| You bring | FashionGraph answers with |
|---|---|
| 📷 a photo of an outfit | a **look review**: garments, techniques, nearest runway houses and era, what works and what to change |
| 💬 *"Style me for a gallery opening, I like The Row and Lemaire"* | **styling advice** as cards, with pieces, palette and reasons |
| 🏛 *"Chanel"* or *"who founded Prada?"* | a **house page**: founder, designers over time, and every decade on the runway with its signature |
| 📈 *"Is quiet luxury still trending?"* | a **trend report** with a score and cited evidence |
| 🧵 *"An outfit like Prada for 600"* | a real Prada look **rebuilt from garments in stock**, with prices and links |
| ✂️ a **mood board** of pictures, colours and words | an outfit that takes over its clothes, colours and mood, and follows every change |
| 🪡 *"A minimalist Scandinavian menswear label"* | a **Brand DNA**: aesthetic, values, materials, silhouettes, palette, positioning |

Requests work in English and Russian.

---

## Architecture

FashionGraph is an **agent-with-tools**, not a rigid pipeline. Clear requests are routed by rules and answered at once; open ones go to the agent, which picks its tools and reasons over a shared **Fusion Context**.

```mermaid
flowchart TB
    U["Photo · Question<br>Brief · Mood board"]:::input
    U --> R{"Request routing<br>by rules"}:::brain

    R -->|clear request| D["Direct answer<br>house page<br>search · outfit"]:::cap
    R -->|open request| A["ReAct agent<br>thinks, acts, observes"]:::brain

    A --> C1["👗 Personal Stylist"]:::cap
    A --> C2["🪡 Brand Bootstrapper"]:::cap
    A --> C3["📈 B2B Intelligence"]:::cap

    subgraph FC["Fusion Context"]
        direction LR
        KG[("Knowledge Graph<br>28k triples<br>ontology")]:::store
        RAG[("RAG<br>books · articles")]:::store
        VIS["Vision<br>FashionSigLIP<br>Qwen2.5-VL<br>styling heads"]:::store
        SHOP[("Live catalogue<br>34 shops")]:::store
        MEM["Memory"]:::store
    end

    C1 & C2 & C3 --> FC
    D --> FC
    WEB(["🌐 Web search"]):::ext --> A
    WEB -. "extracted and kept" .-> KG

    FC --> OUT["Output Contract<br>how deep, in which format"]:::brain
    OUT --> UI["Canvas<br>cards · outfits<br>house pages · boards"]:::input

    classDef input fill:#f3efe5,stroke:#b98a52,color:#171818
    classDef brain fill:#171818,stroke:#171818,color:#ffffff
    classDef cap fill:#7a2a22,stroke:#7a2a22,color:#ffffff
    classDef store fill:#dfe9ef,stroke:#8fb0c4,color:#171818
    classDef ext fill:#ffffff,stroke:#d8371f,color:#171818
    style FC fill:#f6f9fb,stroke:#8fb0c4,color:#171818
```

**Core components**

- **Request routing** — [`fg/shop/route.py`](fg/shop/route.py) recognises clear requests by rules, with no model and no waiting. Everything else goes to the agent. `FashionRouter` offers the same capabilities by intent (analyze, bootstrap, style…) to the command line and other clients.
- **`ReActAgent`** — chooses among eight tools step by step, and turns what it finds into typed cards.
- **`ContextBuilder` → `FusionContext`** — fuses **KG facts (precise, relational, traceable)** *first*, then **RAG passages**, plus session **memory**. Visual and trend signals plug into the same seam.
- **`OutputContract`** — one policy object controls depth (*surface / detailed / expert*) × format (*chat / report / canvas*), so the same reasoning renders correctly for a consumer or a buyer.
- **Graceful degradation everywhere** — every heavy component (embedder, KG, RAG, VLM) is optional; the system runs, just with less grounding, if one is missing.

---

## The agent — tools and self-growing knowledge

The KG and RAG are static snapshots; the agent makes the system *live*.

- **Autonomous ReAct agent** — the model decides, mid-reasoning, when it needs a tool: the **knowledge graph** for established relational facts, or **live web search** (DuckDuckGo, no API key) for anything current or unknown (who holds a role *now*, latest collections, trends), or one of its styling, analysis and shopping tools. A bounded Thought → Action → Observation loop, backend-agnostic (works on local Ollama, MLX, or an API), with inline **source citations**.
- **Self-feeding knowledge ("eats data").** After answering, the agent folds what it just read back into its own memory — page text is chunked, **extracted into KG triples** and **indexed into RAG** through the *exact same* pipeline used for books and Wikipedia. The knowledge base grows with use.
- **One ingestion pipeline, many mouths.** Books, Wikipedia, styling datasets, and live web all flow through one source registry → the same `extract_triples` + RAG indexer. Adding a corpus (e.g. a shelf of fashion-history books, ~800k words) is a one-line source registration that feeds **both** the graph and retrieval.

```mermaid
flowchart LR
    Q["Question<br>+ selected cards"]:::input --> T["Thought"]:::brain
    T --> ACT{"Which tool?"}:::brain
    ACT --> K["kg"]:::tool & S["search"]:::tool & ST["style · brand"]:::tool & TR["trend · forecast"]:::tool & GO["goes_with · shop"]:::tool
    K & S & ST & TR & GO --> O["Observation"]:::brain
    O -->|not enough yet| T
    O -->|enough| ANS["Answer with sources<br>+ cards on the canvas"]:::input
    S -. "after answering" .-> GROW["extract → graph<br>index → RAG"]:::store

    classDef input fill:#f3efe5,stroke:#b98a52,color:#171818
    classDef brain fill:#171818,stroke:#171818,color:#ffffff
    classDef tool fill:#7a2a22,stroke:#7a2a22,color:#ffffff
    classDef store fill:#dfe9ef,stroke:#8fb0c4,color:#171818
```

| Tool | What it does | Built on |
|---|---|---|
| `kg` | looks up a house, designer or concept, and draws its lineage card | the knowledge graph |
| `search` | reads the live web and cites it | DuckDuckGo, page extraction |
| `style` | styling advice with outfits, palette and reasons | LLM grounded in the graph and passages |
| `brand` | defines a brand's DNA | LLM grounded in the graph and passages |
| `trend` | analyses a trend, or rates how plausible it is, with evidence on both sides | LLM grounded in the graph and passages |
| `goes_with` | completes a look, or rates how well pieces go together | co-occurrence in real outfits (Polyvore) |
| `forecast` | predicts the sales curve of a new product | similar past products (Visuelle 2.0) |
| `shop` | finds real garments, or a whole outfit within a budget | the live catalogue and the runway archive |

The agent also sees what is selected on the canvas, so *"make it less formal"* changes that card.

---

## The knowledge graph (the spine)

A local, zero-dependency **SQLite triple store** with an explicit ontology. The schema is deliberately small, because a constrained schema is what keeps LLM-assisted extraction reliable (NER + entity linking, after the Farfetch approach). Full commands are in [`KG_README.md`](KG_README.md).

```mermaid
flowchart LR
    COL["Collection<br>1,948"]:::hub -->|part_of| B["Brand<br>1,063"]:::hub
    COL -->|by_designer| DES["Designer<br>396"]:::who
    B -->|creative_director<br>founded_by| DES
    DES -->|successor_of| DES
    B -->|based_in| PL["Place"]:::ctx
    B -->|executive| P["Person"]:::who
    B -->|known_for| AE["Aesthetic<br>983"]:::ctx
    B -->|resembles| B
    COL -->|features| G["Garment<br>1,515"]:::thing
    COL -->|uses_material| M["Material<br>764"]:::thing
    COL -->|uses_technique| T["Technique"]:::thing
    COL -->|has_silhouette| S["Silhouette"]:::thing
    COL -->|from_era| E["Era"]:::ctx
    G -->|goes_with| G

    classDef hub fill:#171818,stroke:#171818,color:#ffffff
    classDef who fill:#7a2a22,stroke:#7a2a22,color:#ffffff
    classDef thing fill:#ecd9b8,stroke:#b98a52,color:#171818
    classDef ctx fill:#dfe9ef,stroke:#8fb0c4,color:#171818
```

*The main classes with their node counts, and some of the 26 relations.*

- **~28k triples, 14 classes, 26 typed relations.** The graph covers houses, designers, people, runway collections, garments, materials, silhouettes, techniques, styles, eras and places. It is grown from Wikipedia and book text, fashion media, Wikidata and DBpedia, runway imagery and open datasets (Fashionpedia, a product catalogue, Visuelle 2.0, RichWear).
- **Ontology enforcement.** Every triple is type-checked against the schema. Vague relations are resolved by their type pair, and off-domain entities are filtered out.
- **Entity resolution and repair.** Canonical keys with alias merging (Christian Dior / Dior Homme → *dior*; YSL → *saint laurent*), separation of persons from houses, and curated designer tenures from Wikidata.
- **Reasoning.** Multi-hop paths ("how are Céline and Dior connected?"), rule-based inference (successor-of, signatures, eras) and OWL 2 RL reasoning.
- **Provenance and trust.** Every triple remembers its source. What a language model read out of articles is kept apart from what Wikidata, curated tables or image measurements say, and house pages show only the checked part.
- **RDF / SPARQL export.** Turtle and TriG with one named graph per source, and a SPARQL runner.
- **Evaluation.** Question answering on 34 held-out questions reaches F1 0.83. Link prediction with DistMult reaches MRR 0.16, against 0.11 for a popularity baseline.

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
- **Garment reading** — small heads that tell the kind, colour, slot and gender of any product photo, and what a look wears in each slot. They connect runway looks to real garments.
- **Cutting** — subjects and clothes are cut out of pictures for mood boards, by background, by the garment segmenter or by hand.

---

## Language, retrieval & fine-tuning

- **RAG** over ChromaDB with **Reciprocal Rank Fusion**, fused with KG facts (structured grounding leads, passages support).
- **Provider-agnostic LLM interface** — local (Ollama / MLX) or API backends behind one `chat()`/`complete()` seam, with native multimodal message support.
- **Fashion-LLM domain adaptation.** A full fine-tuning data pipeline was built and the stylist model was LoRA-adapted for on-domain voice and reasoning:
  - **~775k-word domain corpus** — fashion-history and theory books, museum catalogues (OCR-recovered from scans), *Fashion Studies Journal* criticism, and a fashion-blog dataset, cleaned and chunked.
  - **3,000+ instruction pairs** — *manufactured from the knowledge graph itself* (triples → Q/A, multi-hop paths → "how are X and Y connected", fabric ontology → material Q/A), plus VLM runway captions and a styling-instruct seed. Grounded and deterministic — no hallucinated training facts.
  - Trained via **MLX-LM LoRA on Apple Silicon** (val loss roughly halved on held-out styling prompts), served through the existing LLM interface with **zero upstream code changes**. Facts remain with RAG/KG at inference — the fine-tune is the *fluency/behaviour* layer, not a fact store.

---

## From a look to garments you can buy

The stylist does not stop at advice. It reads the live database of **FashionDealRadar**, a sister project (63,579 garments, 34 shops), and dresses you from it.

```mermaid
flowchart LR
    IN["Runway look · photo · garment<br>house · mood board"]:::input --> SL["Read every slot<br>outerwear · top · bottom · dress<br>shoes · bag · hat"]:::brain
    SL --> CP["Colour plan<br>for the whole outfit"]:::brain
    CP --> RK["Closest garments<br>per slot"]:::brain
    CAT[("Live catalogue<br>read-only")]:::store --> RK
    TA["Your likes"]:::store --> RK
    RK --> BG["Best combination<br>within the budget"]:::brain
    BG --> OF["Outfit<br>prices · links · swaps"]:::input

    classDef input fill:#f3efe5,stroke:#b98a52,color:#171818
    classDef brain fill:#171818,stroke:#171818,color:#ffffff
    classDef store fill:#dfe9ef,stroke:#8fb0c4,color:#171818
```

- **Always from a real look.** Models that predict "what goes with this" never beat always suggesting black. So an outfit starts from somebody who is already dressed.
- **Colours are planned together**, so that every piece fits the look *and* the other pieces.
- **Budget as a constraint**, solved exactly over a price grid. If it is too small, hat, bag and outerwear are left out first, and the outfit says so.
- **Change it in words**: *"cheaper"*, *"all black"*, *"no hat"*, *"for men"*.
- **Never ingested.** Prices expire within days, so products stay out of the graph; a house page shows its current price range instead.

Method, numbers and what did not work: [docs/SHOP.md](docs/SHOP.md).

---

## The interface — an infinite creative canvas

FashionGraph is not a chat box. The front end (React + Vite) is a **canvas** the system works *on*, with one line of input for everything.

- 🧩 **Typed cards as objects** — every answer lands as something you can move, select and refine: **styling** with real colour swatches, **trend** with a score and evidence, **lineage** from the graph's own relations, **brand DNA**, **look review**, **house pages**, **outfits**.
- 🧵 **Threads that do something** — a red thread from one thing to another means *use this*. Whatever is threaded into an outfit is worn or sets its direction, and the outfit is fitted again when it changes.
- ✂️ **Mood boards** — the visual way to brief the system. Pin pictures of anything (web, museum, 87,547 runway looks, 48,050 street photos, your own), colours, words and clothes; cut, tear, tape and layer them. Or type *"moodboard: rainy Berlin"* and start from a finished collage.
- 🎚 **Outfits you can handle** — a live budget slider, alternatives for every piece, limits you can read and remove. Any outfit can be laid out as a collage.
- 🔁 **Refine in place** — select a card, say *"make it less formal,"* and it comes back changed.
- ✏️ **Sketch and note** — draw a silhouette for the vision model to read, write on the wall, ask about a group of things together.
- 💾 **Persistent** — boards are kept and can be saved, exported as a picture, and undone step by step.
- 🎨 **Generative head (planned)** — a diffusion module to *generate* new garments and looks from a brief or a board.

Why it looks and works this way: [docs/DESIGN.md](docs/DESIGN.md).

---

## Results

**The encoder** — these are reported in the paper, and the scripts are listed in [`experiments/README.md`](experiments/README.md):

| Evaluation | Result |
|---|---|
| **Taste head** on held-out Surrey votes (base-photo-disjoint splits) | **0.636** against 0.673 for nine annotators predicting the tenth on the same pairs |
| **Studio ↔ street transfer** | a head trained only on street posts predicts Surrey votes at 0.59–0.61, worth ≈45 of a new annotator's votes |
| **Styling vocabulary** (Fashionpedia, linear probes) | AUROC 0.90 (24 techniques), 0.93 (260 details) |
| **Occasion from the image** (counterbalanced benchmark) | pair score 0.85; an image-blind prior scores exactly 0.50 |
| **Designer recognition** (22 houses, held-out house-years) | top-1 0.66 (chance 0.045) |

**Knowledge graph and shop** — measured on held-out questions, brands and photos ([KG_README.md](KG_README.md), [docs/SHOP.md](docs/SHOP.md)):

| Evaluation | Result |
|---|---|
| Question answering over the graph (34 held-out questions) | F1 0.83 |
| Link prediction (DistMult) | MRR 0.16, against 0.11 for popularity |
| Reading a product: kind / colour / slot | 90.5% / 95.6% / 95.4% |
| Right colour among the garments offered for a street look | 0.59, against 0.53 without the colour model |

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

## Tech stack
  
**Core** — Python 3.10+, PyTorch, Hugging Face, OpenCLIP, SQLite, ChromaDB, NetworkX  
**Vision** — Marqo-FashionSigLIP, Qwen2.5-VL, SegFormer, OpenCV, learned styling, taste and garment heads  
**LLM** — Ollama / MLX (local) or API; MLX-LM LoRA for fine-tuning  
**Serving** — FastAPI (`/agent`, `/route`, `/analyze`, `/compose`, `/compatibility`, `/trend/forecast`, `/house`, `/shop/*`, `/boards`, `/inspire`, `/cutout`)  
**Front end** — React + Vite, a bespoke infinite canvas without a canvas library, editorial type (Bodoni Moda · Archivo)  
**Compute** — Apple Silicon (MLX) for local training/inference, free Colab GPUs for heavier jobs

---

## Run it

You need Python 3.10+, Node 20+ and [Ollama](https://ollama.com).

```bash
git clone https://github.com/TonniChopper/fashiongraph.git && cd fashiongraph
python -m venv venv && source venv/bin/activate
pip install -e ".[app,rag,vision]"        # several GB; ".[app]" alone runs without the vision models
ollama pull qwen2.5:7b-instruct && ollama pull qwen2.5vl:7b
./scripts/run.sh                          # with Ollama running → http://localhost:8000
```

The graph, embeddings, datasets and shop catalogue are not in the repository, because of their size and licences. Without them you have the language model, web search and moodboards. The rest comes back as you add it:

| Part | Where to start |
|---|---|
| Knowledge graph: facts, lineage, house pages | [KG_README.md](KG_README.md) |
| Runway and street archives, embeddings | [experiments/README.md](experiments/README.md) |
| Outfits and shopping | [docs/SHOP.md](docs/SHOP.md) |

<details>
<summary><b>Terminal, development, Docker, tests</b></summary>

```bash
# terminal
fgraph look photo.jpg                                       # review an outfit
fgraph bootstrap --answers examples/brand_answers.example.json  # build a brand from an interview
fgraph analyze "quiet luxury"                               # weigh a trend
fgraph ask "Who has directed both Gucci and Saint Laurent?"
fgraph kg path "Celine" "Dior"
fgraph shop "outfit like Prada for 600 women"

# development: hot reload on :5173, API on :8000
uvicorn fg.api.app:app --reload --port 8000
cd frontend && npm install && npm run dev

# Docker (Ollama stays on the host)
docker compose up --build

# tests: no data, network or GPU needed
pip install -e ".[app,rdf,dev]" && pytest
```

Settings are environment variables with the prefix `FG_`, see [`fg/config.py`](fg/config.py).

</details>

---

## Repository

| | |
|---|---|
| `fg/kg` | ontology, extraction, repair, inference, link prediction, RDF, house pages |
| `fg/vision` | encoder, runway grounding, styling detectors, taste, cutting |
| `fg/brain`, `fg/capabilities` | router, agent, context, memory; stylist, brand, trends |
| `fg/rag`, `fg/llm`, `fg/tools`, `fg/training` | passages, language models, web and picture search, tuning data |
| `fg/shop` | catalogue, reading looks, colour plan, budget |
| `fg/api`, `frontend` | FastAPI server and the React wall |
| `experiments` | the paper, evaluations and the lab notebook |

---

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
- [x] Infinite-canvas front end (React) — typed cards, threads, sketches, refine-in-place, persistence
- [x] Taste study and paper (*The Frozen Eye*), with a Telegram vote bot for pairwise judgments
- [x] Shop layer over FashionDealRadar: search, outfits within a budget, a house's spirit from other labels, a colour plan for the whole outfit
- [x] House pages from checked facts, with designers and runway by decade
- [x] Mood boards from pictures of anything, with cutting, layers and palettes that steer the outfit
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
- Polyvore outfits;
- a fashion product catalogue;
- Wikipedia, Wikidata and DBpedia.

Datasets, embeddings, the KG database and experiment outputs are **not** in the repository. They are downloaded or rebuilt by the scripts (see [`experiments/README.md`](experiments/README.md) and [`KG_README.md`](KG_README.md)), and several of them have research-only licences.

The project draws on the multimodal-knowledge-graph literature (the KG4MM / MM4KG taxonomy, mirror-node MMKG construction, Graph-RAG) and on fashion-specific work (FashionCLIP, Marqo-FashionSigLIP, FashionKLIP, Farfetch NER+EL). The paper's reference list is in [`experiments/paper/arxiv/main.tex`](experiments/paper/arxiv/main.tex).

Pictures found through the web search belong to their owners; each keeps a link to its source. `pyproject.toml` declares the code as MIT, the datasets and models keep their own licences. A non-commercial project by Andrii Kozlov.

---

<div align="center">

**FashionGraph** — where the symbolic and the visual finally share a wardrobe.

</div>
