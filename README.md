<div align="center">

# FashionGraph

### Moodboards that dress you

Pin whatever feels right: a runway look, wet asphalt, a colour, a word.<br>
FashionGraph reads the board and finds an outfit from real shops, within your budget.

<img src="docs/hero.svg" alt="Illustration: a moodboard of cut-out pictures, colours and words, tied by a red thread to an outfit with a budget slider" width="100%">

![python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![react](https://img.shields.io/badge/front%20end-React%20%2B%20Vite-171818)
![local](https://img.shields.io/badge/runs-locally-171818)
![status](https://img.shields.io/badge/status-research%20project-d8371f)

[What it does](#what-it-does) · [Run it](#run-it) · [How it works](#how-it-works) · [Results](#results) · [Paper](#the-paper-the-frozen-eye)

</div>

---

A non-commercial research project by Andrii Kozlov. It joins a fashion **knowledge graph** (who designed what, when, and what it looked like), a **vision encoder** that compares garments with looks, and a **live catalogue** of 34 shops, and puts all three behind an infinite wall for collages.

## What it does

**Make a moodboard out of anything**
- Paste, drop or search for pictures: the web, a museum collection, 87,547 runway looks, 48,050 street photos, clothes from the shops.
- Cut things out by hand or automatically. Tear, tape, overlap, turn and mirror them. Add colours, words and sketches.
- Or type `moodboard: rainy Berlin` and start from a finished collage.
- Save the board as a picture.

**Pull a red thread to an outfit**
- The outfit takes the clothes, colours and mood of the board, and is fitted again whenever the board changes.
- Every piece is a real garment with a price and a link. Drag the budget, swap any piece, keep the ones you like.
- Any outfit can be laid out as a collage of cut-out clothes.

**Say what you want**, in English or Russian

| You type | You get |
|---|---|
| `an outfit like Prada for 600` | a real Prada look, rebuilt from other labels within 600 € |
| `cheaper`, `all black`, `no hat` | the outfit on screen, changed |
| `black leather loafers under 200` | what the shops have |
| `who founded Prada?` | the house: its founder, designers over time, and every decade on the runway |
| `is quiet luxury over?` | an answer from the stylist, a local language model with web search |

Everything except the last row is decided by rules and answered without a language model.

## Run it

You need Python 3.10+ and Node 20+.

```bash
git clone https://github.com/TonniChopper/fashiongraph.git && cd fashiongraph
python -m venv venv && source venv/bin/activate
pip install -e ".[app]"
./scripts/run.sh                # builds the front end, then http://localhost:8000
```

**What works depends on what you have.** Datasets, embeddings, the graph and the shop catalogue are not in the repository, because of their size and licences.

| You add | You get |
|---|---|
| nothing | moodboards, picture search, cutting, colours, saving |
| [Ollama](https://ollama.com) with `qwen2.5:7b-instruct` and `qwen2.5vl:7b` | the stylist, and reviews of your photos |
| `pip install -e ".[app,rag,vision]"` (several GB) | your own photos read as outfits or moods, better cutting, text passages for the stylist |
| the knowledge graph ([how to build it](KG_README.md)) | house pages and facts |
| a product database from FashionDealRadar, plus the runway and street archives ([details](docs/SHOP.md)) | outfits and shopping |

<details>
<summary><b>Development, Docker, terminal, tests</b></summary>

```bash
# development: hot reload on :5173, API on :8000
uvicorn fg.api.app:app --reload --port 8000
cd frontend && npm install && npm run dev

# Docker (Ollama stays on the host)
docker compose up --build

# terminal
fgraph shop "outfit like Prada for 600 women"
fgraph ask "Who has directed both Gucci and Saint Laurent?"
fgraph kg path "Celine" "Dior"

# tests: no data, network or GPU needed
pip install -e ".[app,rdf,dev]" && pytest
```

Settings are environment variables with the prefix `FG_` ([`fg/config.py`](fg/config.py)); `FG_RADAR_DB` points to the product database.

</details>

## How it works

```mermaid
flowchart LR
    B[Moodboard<br>looks · photos · colours · words · clothes] --> R[Read it<br>slot by slot]
    T[One line of text] --> D{Rules}
    D -->|outfit, garment| R
    D -->|a house| H[House page]
    D -->|open question| A[Stylist<br>agent with tools]
    R --> P[Colour plan<br>for the whole outfit]
    P --> K[Best combination<br>within the budget]
    S[(Shops<br>live, read-only)] --> K
    K --> O[Outfit]
    G[(Knowledge graph)] --> H
    G --> A
    W[(Web · passages)] --> A
```

**Outfits start from a real look.** A model that predicts "what goes with this" never beat always suggesting something black. So the system starts from pictures of people who are already dressed, reads what is worn in each slot, plans the colours of the whole outfit, and picks the best combination the budget allows. → [docs/SHOP.md](docs/SHOP.md)

**The knowledge graph** holds about 28,000 statements about houses, designers, collections, materials and silhouettes in 14 classes and 26 relations. It is a SQLite store with an ontology, designer tenures with dates, rule-based and OWL inference, and RDF / SPARQL export. Statements a language model read out of articles are kept apart: the house pages show only checked facts. → [KG_README.md](KG_README.md)

**The eye** is a frozen [Marqo-FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP) encoder with small linear heads on top: garment kind, colour, slot, 344 styling techniques and details, the house and era of a look.

**The stylist** is a ReAct agent on a local model. Its tools are the graph, web search, the shops, outfit advice, trend analysis and a sales forecast. What it reads can be added to the graph and the passages.

**The interface** and why it looks this way: [docs/DESIGN.md](docs/DESIGN.md).

## Results

**The shop**, on held-out data (method and what failed: [docs/SHOP.md](docs/SHOP.md))

| | |
|---|---|
| Kind / colour / slot of a product | 90.5% / 95.6% / 95.4% |
| Right colour among the options for a street look, average of seven slots | 0.59, against 0.53 without the colour model |
| Answer time for an outfit | about 0.1 s, once the catalogue is loaded |

**The graph** ([KG_README.md](KG_README.md))

| | |
|---|---|
| Questions answered from the graph, 34 held out | F1 0.83 |
| Link prediction (DistMult), mean reciprocal rank | 0.16, against 0.11 for popularity |

**The encoder**, from the paper

| | |
|---|---|
| Shared taste, held-out votes | 0.636, against 0.673 for nine annotators predicting the tenth |
| Styling vocabulary (AUROC) | 0.90 for 24 techniques, 0.93 for 260 details |
| Occasion from the image | 0.85, where a guess without the image scores exactly 0.50 |
| House of an unseen look, 22 houses | 0.66, against 0.045 by chance |

## The paper: *The Frozen Eye*

*Auditing a Fashion Encoder's Sense of Style, Component by Component.* It asks which parts of a stylist's sense of style a general fashion encoder already has. In short: it knows the vocabulary, reads the occasion, and shares the general taste of people from a studio panel to a street crowd. What suits a body is an interaction it misses, and a person's own taste has to be asked for.

[PDF](experiments/paper/arxiv/main.pdf) · [source](experiments/paper/arxiv/main.tex) · [how to reproduce every number](experiments/README.md)

## Repository

| | |
|---|---|
| `fg/shop` | catalogue, reading looks, colour plan, budget, request routing |
| `fg/kg` | ontology, extraction, repair, inference, RDF, house pages |
| `fg/vision`, `fg/capabilities` | encoder, cutting, styling detectors, look review, trends |
| `fg/brain`, `fg/rag`, `fg/llm`, `fg/tools` | agent, passages, language models, web and picture search |
| `fg/api`, `frontend` | FastAPI server and the React wall |
| `experiments` | the paper, evaluations and the lab notebook |
| `docs` | design and shop notes |

## What is next

- Watch people who have never seen it make an outfit, and fix where they get stuck.
- Measure on real boards how strongly a mood picture should steer the clothes.
- Check the statements the graph took from articles, instead of only hiding them.
- Personal taste from a short consultation, as the paper suggests.

## Data and licences

Built on Fashion144k, Fashionpedia, the Surrey fashion aesthetics set, a Vogue runway archive, RichWear, Visuelle 2.0, a product catalogue, Wikipedia and Wikidata. None of them is redistributed here, and several allow research use only: [where to get them](experiments/README.md#1-data-not-redistributed).

Pictures found through the web search belong to their owners. They are for your own boards, and each keeps a link to its source.

`pyproject.toml` declares the code as MIT; the datasets and models keep their own licences.
