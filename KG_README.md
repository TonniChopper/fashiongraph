# FashionGraph knowledge graph — how to run

Course project for *Creation and Application of Knowledge Graphs* (LUH, WS26/27). The KG is a fashion graph of
houses, designers, runway collections, garments, materials and styles (14 classes, 26 relations, ~28k triples + ~15k OWL-inferred),
built from Wikipedia/books text, runway images and open datasets, and used by a stylist that answers questions
from it.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[rdf,dev]"          # rdflib for RDF/SPARQL, pytest
```

The graph files are not stored in git, because they are large and are rebuilt from data. Only the hand-written inputs are: `data/kg/brands.yaml`, `tenures_curated.csv` and `executives_curated.csv`. After building, the working store is `data/kg/fashion_kg.sqlite`, with RDF exports in `data/kg/fashion_kg.ttl` (Turtle, with the ontology) and `data/kg/fashion_kg.trig` (one named graph per source). A ready-made snapshot of the RDF export is attached to the repository's GitHub Releases.

## Commands

| step | command | output |
|---|---|---|
| ontology report / clean / figure | `python -m fg.kg.ontology report` (`clean`, `diagram`) | types and relations vs the ontology |
| grow from datasets (no LLM) | `python -m fg.kg.expand all` | Fashionpedia, product catalogue, VISUELLE 2.0, RichWear, runway styling |
| brand list + fashion-site articles (internet) | `python -m fg.kg.brands harvest --tier street` (no `--tier` = all 139) | pages cached in `data/kg/web_brands/<brand>.json` |
| facts from those articles (Ollama) | `python -m fg.kg.brands extract --tier street` | `data/kg/web_brands/<brand>.triples.jsonl`, resumable |
| runway reviews + news from `data/raw/trafilatura` (Ollama) | `python -m fg.kg.articles extract` (`stats` first, no LLM; `--kind show --redo` re-runs the reviews) | `data/kg/web_articles/triples.jsonl`, resumable; 228 of 338 articles (lifestyle, index pages, <80 words skipped), 118 reviews become collections |
| brand tiers + article facts into the KG | `python -m fg.kg.brands load` (`stats`) | `has_tier`, web triples (source `web:<url>`), then ontology clean |
| check article facts with an LLM judge | `python -m fg.kg.brands check --n 100` | `experiments/out/kg_web_check.csv` (column `human` for a hand check) |
| enrich from Wikidata / DBpedia | `python -m fg.kg.enrich --only-existing --source wikidata` | founders, HQ, parent company |
| entity-resolution repair | `python -m fg.kg.repair` | person vs house, merges; backup + `experiments/out/kg_repair_report.json` |
| link free-text values to the vocabulary | `python -m fg.kg.vocab_link` (`embed`, `embed --apply`) | phrases like "Silk or satin" -> silk, satin; report `experiments/out/vocab_link_report.json` |
| tenures from Wikidata (internet) | `python -m fg.kg.tenures fetch` | `data/kg/tenures_wikidata.csv` (the curated table is `data/kg/tenures_curated.csv`) |
| deepen: tenures + rules + visual links | `python -m fg.kg.infer` | by_designer, successor_of, signatures, eras, resembles; `experiments/out/kg_deepen_report.json` |
| link prediction (TransE / DistMult) | `python -m fg.kg.linkpred eval` (`predict`) | MRR, Hits@k vs popularity; candidates in table `predicted` |
| export to RDF | `python -m fg.kg.rdf_export export` | `data/kg/fashion_kg.ttl`, `.trig` |
| OWL 2 RL reasoning | `python -m fg.kg.owl reason` | inferred facts in `data/kg/fashion_kg_owl.ttl` (inverses, symmetric, transitive `within`, chains `active_in` / `in_tier` / `worked_in_tier`), disjoint-class check; report `experiments/out/kg_owl_report.json` |
| validate with SPARQL | `python -m fg.kg.rdf_export validate` | triples outside the allowed class pairs (expected 0) |
| run a SPARQL query | `python -m fg.kg.rdf_export query experiments/sparql/q03_multi_house_designers.rq` | table |
| evaluation (20 questions) | `python experiments/kg_qa_eval.py` | `experiments/out/kg_qa_results.{json,md}` |
| evaluation, 20 brand questions | `python experiments/kg_qa_eval.py --questions experiments/kg_qa/questions_brands.json --tag brands --web` | streetwear founders/cities, collab pairs, tier × city, owners; `--web` adds the 853 articles to the text baseline |
| interactive viewer data | `python experiments/kg_viz_export.py` (needs networkx, scipy) | `data/processed/kg_viz/{nodes,edges,meta}.json` + ontology figure |
| evaluation with an LLM reader | `python experiments/kg_qa_eval.py --llm` | needs Ollama (`qwen2.5:7b-instruct`) or `OPENAI_API_KEY` |
| tests | `pytest tests/test_ontology.py tests/test_repair.py tests/test_rdf_export.py tests/test_tenures_infer.py tests/test_linkpred.py tests/test_vocab_link.py tests/test_brands.py tests/test_owl.py tests/test_kg.py tests/test_articles.py` | |

Order to rebuild from scratch: `kg build` → `ontology clean` → `expand all` → `brands load` → `enrich` → `repair` → `vocab_link`
→ `tenures fetch` → `infer` → `linkpred predict` → `rdf_export export` → `rdf_export validate` → `owl reason`.

Graph queries from the CLI (stylist side): `fgraph kg query "Prada"`, `fgraph kg path "Celine" "Dior"`,
`fgraph kg who based_in Milan`; the agent: `fgraph ask "Who has directed both Gucci and Saint Laurent?"`.

## Files

- `fg/kg/ontology.py` — the 14 classes, 26 relations and allowed (subject, object) class pairs; cleanup.
- `fg/kg/articles.py` — older scraped articles (WWD, Vogue, Hypebeast, Dazed, ...): a review's look facts go to a `collection` node (`part_of` the house); house facts from news also count when the headline names both sides.
- `fg/kg/brands.py` — curated brand list (`data/kg/brands.yaml`, tiers + aliases) and facts from fashion-media articles.
- `fg/kg/owl.py` — OWL axioms and the OWL 2 RL reasoner run.
- `fg/kg/extractor.py`, `fg/kg/build.py` — LLM extraction with a fixed schema from Wikipedia and books.
- `fg/kg/schema.py` — entity normalisation and aliases; `fg/kg/repair.py` — the repair pass.
- `fg/kg/tenures.py` — dated tenures (curated + Wikidata); `fg/kg/infer.py` — rule inference;
  `fg/kg/visual_links.py` — visual `resembles` links; `fg/kg/linkpred.py` — KG embeddings in numpy;
  `fg/kg/vocab_link.py` — free-text values linked to vocabulary nodes.
- `fg/kg/expand.py`, `fg/kg/enrich.py`, `fg/kg/fabrics.py` — dataset growth, Wikidata/DBpedia, fabric ontology.
- `fg/kg/rdf_export.py` — RDF export, SPARQL runner and validation; `experiments/sparql/*.rq` — example queries.
- `fg/kg/house.py` — the page of a house for the app: only statements from Wikidata, DBpedia, the curated tables and image measurements; what was read out of articles is counted, not shown.
- `fg/kg/reasoning.py` — paths and multi-hop queries; `fg/brain/agent.py` — the agent that uses the KG.
- `experiments/kg_qa/questions.json`, `experiments/kg_qa_eval.py` — the evaluation.
