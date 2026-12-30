<div align="center">

# FashionGraph

### An AI stylist and designer that reasons over a fashion knowledge graph

It sees a garment, places it among houses, designers, materials and eras,<br>and answers as a stylist, a brand designer or a trend analyst.

<img src="docs/hero.svg" alt="A look is read through a knowledge graph of houses, designers and materials and comes out as styling, brand and trend advice" width="100%">

![python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![models](https://img.shields.io/badge/models-local%20(Ollama%20%C2%B7%20MLX)-171818)
![graph](https://img.shields.io/badge/knowledge%20graph-28k%20statements-7a2a22)
![status](https://img.shields.io/badge/status-research%20project-d8371f)

[What it does](#what-it-does) · [Architecture](#architecture) · [Knowledge graph](#the-knowledge-graph) · [Vision](#vision) · [Stylist](#language-and-the-agent) · [Shop](#from-a-look-to-real-garments) · [Interface](#the-interface) · [Results](#results) · [Run it](#run-it)

</div>

---

## Why

Fashion AI is usually one of two things: a **knowledge graph** made from text, which has never seen a garment, or a **vision model**, which has seen millions and knows nothing about any of them. FashionGraph joins the two. A house in the graph carries facts *and* the look of its collections, so a photo can be placed in the graph and the graph can explain the photo.

Instead of *"this is a beige coat"*, the system can say which houses the look is near, who designed them at the time, what it is made of, what goes with it, and where to buy something like it.

## What it does

One system, three roles. They share the same graph, vision models, language model and memory.

| Role | For | What it does |
|---|---|---|
| **Personal stylist** | a person | reviews an outfit from a photo, names its techniques and lineage, gives styling advice, says what goes with what you own, builds outfits from real garments within a budget |
| **Brand designer** | an independent designer | turns a guided interview into a brand: aesthetic, values, materials, silhouettes, palette, positioning, first collection direction |
| **Trend analyst** | brands and buyers | weighs the evidence for and against a trend, traces the lineage of houses and designers, forecasts the sales curve of a new product |

## Architecture

```mermaid
flowchart TB
    U["Photo · question · brief · moodboard"] --> A["Router and agent"]
    A --> C1["Personal stylist"] & C2["Brand designer"] & C3["Trend analyst"]
    C1 & C2 & C3 --> F

    subgraph F["Shared context"]
      KG[("Knowledge graph")]
      VIS["Vision<br>FashionSigLIP · Qwen2.5-VL"]
      RAG[("Text passages")]
      WEB["Web search"]
      SHOP[("Shops, live")]
    end

    F --> O["Cards, outfits, reports"]
    WEB -. "what it reads can be kept" .-> KG
```

- The **router** recognises what is asked for and starts only what is needed. Clear requests are routed by rules, open ones go to the agent.
- The **context** puts graph facts first, then text passages, then the memory of the session.
- Every heavy part is **optional**. Without the graph, the vision model or the language model the rest still runs, with less to say.

## The knowledge graph

The core of the project: about **28,000 statements** in **14 classes and 26 relations** about houses, designers, collections, garments, materials, silhouettes, techniques, eras and places. It is a local SQLite store with an explicit ontology.

- **Sources:** Wikipedia and books, Wikidata and DBpedia, fashion media, runway images, and open datasets.
- **Ontology:** every statement is checked against the allowed classes. Names are merged (Christian Dior and Dior Homme are *dior*), and people are kept apart from the houses named after them.
- **Time:** dated tenures say who designed for a house and when; signatures are measured for each decade.
- **Reasoning:** paths between entities, rules for successors, signatures and eras, and OWL 2 RL inference.
- **Exchange:** RDF with one named graph for each source, and SPARQL.
- **Trust:** statements that a language model read out of articles are marked. The house pages show only checked ones.

How to build, query and evaluate it: [KG_README.md](KG_README.md)

## Vision

A frozen [Marqo-FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP) encoder, with small models trained on top:

- **Runway grounding.** A photo is compared with 89,718 looks from 22 houses (1991–2026), and the graph is entered through the nearest ones. A linear head names the house of an unseen look and estimates its year.
- **Styling vocabulary.** 344 detectors: 24 techniques, 260 garment details, 60 styling moves.
- **Taste.** A model of shared preference learnt from pairwise votes, with body shape projected out so that it never ranks bodies.
- **Look review.** Qwen2.5-VL reads the photo itself; the graph and the detectors keep it to what is there.
- **The other way round.** Signatures and materials measured on runway images go back into the graph.

## Language and the agent

- **A local language model** through Ollama or MLX, or any OpenAI-compatible API, behind one interface.
- **A ReAct agent** that decides when to use a tool: the graph, web search, styling, brand DNA, trend analysis, compatibility, sales forecast, shops. Answers cite their sources.
- **Text passages** from books, museum catalogues and articles in ChromaDB, combined with the graph.
- **Memory that grows.** What the agent reads on the web can be extracted into the graph and the passages, through the same pipeline as the books.
- **A tuned stylist voice.** LoRA on about 775,000 words of fashion writing and 3,000 instruction pairs made from the graph. Facts stay in the graph; the tuning is for tone and behaviour.

## From a look to real garments

The stylist can dress you from a live catalogue of 63,579 garments in 34 shops, read from the database of a sister project, FashionDealRadar.

- *"An outfit like Prada for 600"* takes a real Prada look, reads it slot by slot, plans the colours of the whole outfit and finds the best combination from other labels within the budget.
- It can start from a runway look, a photo, a garment, a house or a moodboard.
- Products stay out of the graph, because prices expire within days.

Method, measurements and what did not work: [docs/SHOP.md](docs/SHOP.md)

## The interface

An infinite wall (React) where the system works with you. Answers arrive as cards: style advice, brand DNA, trend reports, look reviews, house pages, outfits. A red thread from one thing to another means "use this".

**Moodboards** are the visual way to brief it. Pin runway looks, street photos, paintings, any picture, colours and words; cut, tear and layer them. The outfit threaded to the board follows its clothes, colours and mood.

Requests work in English and Russian: `Chanel`, `what goes with a camel coat?`, `is quiet luxury over?`, `cheaper`, `moodboard: rainy Berlin`.

Why it looks this way: [docs/DESIGN.md](docs/DESIGN.md)

## Results

| | |
|---|---|
| **Knowledge graph** | |
| Questions answered from the graph, 34 held out | F1 0.83 |
| Link prediction (DistMult), mean reciprocal rank | 0.16, against 0.11 for popularity |
| **Vision** | |
| House of an unseen look, 22 houses | 0.66, against 0.045 by chance |
| Styling vocabulary, AUROC | 0.90 for 24 techniques, 0.93 for 260 details |
| Occasion from the image | 0.85, where a guess without the image scores exactly 0.50 |
| Shared taste, held-out votes | 0.636, against 0.673 for nine annotators predicting the tenth |
| **Shop** | |
| Kind, colour and slot of a product | 90.5%, 95.6%, 95.4% |
| Right colour among the options for a street look | 0.59, against 0.53 without the colour model |

Earlier internal tests of the language side, not repeated since: answers with the graph were preferred in about 63% of blind comparisons with ungrounded ones, and the tuned model in about 68% against the base model. An LLM was the judge, so read them as a hint.

### The paper: *The Frozen Eye*

*Auditing a Fashion Encoder's Sense of Style, Component by Component.* Which parts of a stylist's eye does a general fashion encoder already have? It knows the vocabulary, reads the occasion, and shares the general taste of people from a studio panel to a street crowd. What suits a body is an interaction it misses, and a person's own taste has to be asked for.

[PDF](experiments/paper/arxiv/main.pdf) · [source](experiments/paper/arxiv/main.tex) · [how to reproduce every number](experiments/README.md)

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

## Repository

| | |
|---|---|
| `fg/kg` | ontology, extraction, repair, inference, link prediction, RDF, house pages |
| `fg/vision` | encoder, runway grounding, styling detectors, taste, cutting |
| `fg/brain`, `fg/capabilities` | router, agent, context, memory; stylist, brand, trends |
| `fg/rag`, `fg/llm`, `fg/tools`, `fg/training` | passages, language models, web search, tuning data |
| `fg/shop` | catalogue, reading looks, colour plan, budget |
| `fg/api`, `frontend` | FastAPI server and the React wall |
| `experiments` | the paper, evaluations and the lab notebook |

## Roadmap

- [x] Knowledge graph with ontology, inference, RDF and a held-out evaluation
- [x] Runway grounding, styling detectors, look review from a photo
- [x] Agent with web search and growing memory; tuned stylist voice
- [x] Brand designer, trend analysis, sales forecast
- [x] Interface with cards, moodboards and real garments
- [x] Paper on what a frozen encoder knows about style
- [ ] Personal taste from a short consultation
- [ ] Suggesting styling techniques for a given outfit
- [ ] Generating new garments and looks from a brief or a board
- [ ] The full cycle, from a trend to a collection, in one run

## Data and licences

Built on Wikipedia, Wikidata, DBpedia, a Vogue runway archive, Fashion144k, Fashionpedia, the Surrey fashion aesthetics set, RichWear, Visuelle 2.0, Polyvore outfits and a product catalogue. None of them is redistributed here, and several allow research use only: [where to get them](experiments/README.md#1-data-not-redistributed). Pictures found through web search belong to their owners.

`pyproject.toml` declares the code as MIT; datasets and models keep their own licences. A non-commercial project by Andrii Kozlov.
