# FashionGraph knowledge graph — how to run

Course project for *Creation and Application of Knowledge Graphs* (LUH, WS26/27). The KG is a fashion graph of
houses, designers, runway collections, garments, materials and styles (13 classes, 25 relations, ~22k triples),
built from Wikipedia/books text, runway images and open datasets, and used by a stylist that answers questions
from it.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[rdf,dev]"          # rdflib for RDF/SPARQL, pytest
```

The graph files are not stored in git, because they are large and are rebuilt from data. After building, the working store is `data/kg/fashion_kg.sqlite`, with RDF exports in `data/kg/fashion_kg.ttl` (Turtle, with the ontology) and `data/kg/fashion_kg.trig` (one named graph per source). A ready-made snapshot of the RDF export is attached to the repository's GitHub Releases.

## Commands

| step | command | output |
|---|---|---|
| ontology report / clean / figure | `python -m fg.kg.ontology report` (`clean`, `diagram`) | types and relations vs the ontology |
| grow from datasets (no LLM) | `python -m fg.kg.expand all` | Fashionpedia, product catalogue, VISUELLE 2.0, RichWear, runway styling |
| enrich from Wikidata / DBpedia | `python -m fg.kg.enrich --only-existing --source wikidata` | founders, HQ, parent company |
| entity-resolution repair | `python -m fg.kg.repair` | person vs house, merges; backup + `experiments/out/kg_repair_report.json` |
| link free-text values to the vocabulary | `python -m fg.kg.vocab_link` (`embed`, `embed --apply`) | phrases like "Silk or satin" -> silk, satin; report `experiments/out/vocab_link_report.json` |
| tenures from Wikidata (internet) | `python -m fg.kg.tenures fetch` | `data/kg/tenures_wikidata.csv` (the curated table is `data/kg/tenures_curated.csv`) |
| deepen: tenures + rules + visual links | `python -m fg.kg.infer` | by_designer, successor_of, signatures, eras, resembles; `experiments/out/kg_deepen_report.json` |
| link prediction (TransE / DistMult) | `python -m fg.kg.linkpred eval` (`predict`) | MRR, Hits@k vs popularity; candidates in table `predicted` |
| export to RDF | `python -m fg.kg.rdf_export export` | `data/kg/fashion_kg.ttl`, `.trig` |
| validate with SPARQL | `python -m fg.kg.rdf_export validate` | triples outside the allowed class pairs (expected 0) |
| run a SPARQL query | `python -m fg.kg.rdf_export query experiments/sparql/q03_multi_house_designers.rq` | table |
| evaluation (20 questions) | `python experiments/kg_qa_eval.py` | `experiments/out/kg_qa_results.{json,md}` |
| evaluation with an LLM reader | `python experiments/kg_qa_eval.py --llm` | needs Ollama (`qwen2.5:7b-instruct`) or `OPENAI_API_KEY` |
| tests | `pytest tests/test_ontology.py tests/test_repair.py tests/test_rdf_export.py tests/test_tenures_infer.py tests/test_linkpred.py tests/test_kg.py` | |

Order to rebuild from scratch: `kg build` → `ontology clean` → `expand all` → `enrich` → `repair` → `vocab_link`
→ `tenures fetch` → `infer` → `linkpred predict` → `rdf_export export` → `rdf_export validate`.

Graph queries from the CLI (stylist side): `fgraph kg query "Prada"`, `fgraph kg path "Celine" "Dior"`,
`fgraph kg who based_in Milan`; the agent: `fgraph ask "Who has directed both Gucci and Saint Laurent?"`.

## Files

- `fg/kg/ontology.py` — the 12 classes, 21 relations and allowed (subject, object) class pairs; cleanup.
- `fg/kg/extractor.py`, `fg/kg/build.py` — LLM extraction with a fixed schema from Wikipedia and books.
- `fg/kg/schema.py` — entity normalisation and aliases; `fg/kg/repair.py` — the repair pass.
- `fg/kg/tenures.py` — dated tenures (curated + Wikidata); `fg/kg/infer.py` — rule inference;
  `fg/kg/visual_links.py` — visual `resembles` links; `fg/kg/linkpred.py` — KG embeddings in numpy;
  `fg/kg/vocab_link.py` — free-text values linked to vocabulary nodes.
- `fg/kg/expand.py`, `fg/kg/enrich.py`, `fg/kg/fabrics.py` — dataset growth, Wikidata/DBpedia, fabric ontology.
- `fg/kg/rdf_export.py` — RDF export, SPARQL runner and validation; `experiments/sparql/*.rq` — example queries.
- `fg/kg/reasoning.py` — paths and multi-hop queries; `fg/brain/agent.py` — the agent that uses the KG.
- `experiments/kg_qa/questions.json`, `experiments/kg_qa_eval.py` — the evaluation.
