# Reproducing *The Frozen Eye*

This folder holds the experiments for the paper. The rest of the repository is the FashionGraph application (stylist, knowledge graph, interface), which the paper does not need. Only four modules from the `fg/` package are imported here: `fg/vision/aesthetics.py`, `fg/vision/embedder.py`, `fg/vision/styling.py` and `fg/config.py`. Scripts in this folder that are not listed below (the vote bot, KG, shop and trend experiments) belong to the application.

The code version used for the arXiv paper is the git tag `frozen-eye-v1`. [`RESULTS_V2.md`](RESULTS_V2.md) is the lab notebook behind it.

**Paper:** *The Frozen Eye: Auditing a Fashion Encoder's Sense of Style, Component by Component* (A. Kozlov). The source is in `experiments/paper/arxiv/main.tex`.

Every number in the paper is produced by one of the scripts below and written as JSON to `experiments/out/`, a folder that is not tracked in git. Results are regenerated, not shipped.

- **Embeddings** need PyTorch and `open_clip`; we computed them once on an Apple M-series laptop.
- **Everything else** is NumPy only and runs on a CPU in minutes.

Run all commands from the repository root.

## 1. Data (not redistributed)

| Data | Where to get it | Expected path |
|---|---|---|
| Surrey fashion aesthetics (Gaur & Mikolajczyk, ICPR 2014) | from the authors | `data/raw/surrey-aesthetics/` |
| Fashion144k (Simo-Serra et al., CVPR 2015) | from the authors (non-commercial) | `data/raw/fashion144k/` |
| Fashionpedia (Jia et al., ECCV 2020) | public, CC BY 4.0 | `data/raw/fashionpedia/` |
| Fashion product images (Kaggle, P. Aggarwal) | Kaggle | `data/raw/fashion-product-images-small/` |
| Vogue runway, top-15 houses | Hugging Face `tonyassi/vogue-runway-top15-512px` | `data/raw/vogue_top15/` |
| RichWear (Huang et al., IEEE Access 2021) | authorisation agreement | `data/raw/richwear/` |
| Visuelle 2.0 (Skenderi et al., CVPRW 2022) | request form on the project page | `data/raw/visuelle/` |

The runway pilot and team-panel votes were collected with `experiments/vote_bot.py`. They are not public: they are pseudonymous votes from the author and four family members.

## 2. Embeddings (PyTorch, once)

```bash
python experiments/embed_surrey.py --surrey data/raw/surrey-aesthetics \
    --out data/embeddings/surrey_fashionsiglip.npz        # Surrey, Marqo-FashionSigLIP
python experiments/confound_baseline.py --surrey data/raw/surrey-aesthetics \
    --out experiments/out/confound_baseline               # the ten photo features (photo floor)
python experiments/embed_zoo.py --models nima topiq_iaa_res50 musiq-ava laion_aes \
    timm:vit_base_patch14_dinov2.lvd142m timm:vit_base_patch16_siglip_384   # other encoders (App. B)
python experiments/embed_people.py fashion144k           # Chictopia street posts
python experiments/embed_people.py fashionpedia
python experiments/embed_people.py texts                 # concept / styling prompts
python experiments/embed_people.py visuelle              # Visuelle 2.0 products
python experiments/vogue_top15.py download && python experiments/vogue_top15.py embed
python experiments/name_directions.py embed              # concept vocabulary (text tower)
```

## 3. Paper sections → scripts

| Paper | Script | Output (`experiments/out/`) |
|---|---|---|
| §3 protocol, ceiling, App. A audit | `taste_v2.py`, `audit_checks.py`, `review_checks.py`, `review_checks2.py --only ceiling` | `taste_v2_results.json`, `audit_checks_results.json`, `review_checks*_results.json` |
| §4 C1 vocabulary | `styling_eval.py labels` then `styling_eval.py` | `styling_eval_results.json` |
| §5 C2 in domain (Table 2, Fig. 1), App. B | `taste_v2.py`, `embed_zoo.py`, `vlm_judge.py pairs` / `score` (Ollama, qwen2.5vl:7b), `review_checks4.py --only encoders mlp` | `taste_v2_results.json`, `vlm_judge_results.json`, `review_checks4_results.json` |
| §5 C2 studio ↔ street transfer | `street_fashionability.py`, `street_taste_head.py`, `vote_value.py --only street surrey`, `review_checks3.py` | `vote_value_results.json`, `review_checks3_results.json` |
| §5 C2 new judgments (Fig. 3) | `runway_eval.py`, `team_eval.py`, `review_checks2.py --only strat equiv` | `runway_eval_results.json`, `team_eval_results.json` |
| §5 C2 sales | `visuelle_sales.py` | `visuelle_sales_results.json` |
| §6 C3 occasion | `context_v2.py build` then `context_v2.py eval`; `runway_eval.py --text` | `context_v2_results.json` |
| Review follow-ups: pilot ties, shared studio–street component | `review_checks5.py` | `review_checks5_results.json` |
| Review follow-up: non-linear (MLP) vs linear head on ~90k street pairs | `review_checks6.py` | `review_checks6_results.json` |
| §7 C4 body | `taste_v2.py` (factorisation), `review_checks.py --only body`, `body_interaction.py` | `body_interaction_results.json` |
| §8 C5 person (Table 3, Fig. 2) | `taste_v2.py` (personal, fewshot), `review_checks.py --only field`, `vote_value.py --only pilot team`, `review_checks3.py`; direction names: `name_directions.py name`, `name_directions_check.py` | `vote_value_results.json`, `name_directions_*` |
| Figures | `make_figures.py` | `experiments/paper/figures/` |

Shared code lives in `experiments/taste_core.py`: Surrey loading, base-photo splits, the Newton Bradley–Terry fit and the human ceilings.

## 4. Notes

- Splits are seeded. `taste_v2.py` uses 10 base-photograph-disjoint splits; method comparisons use the Nadeau–Bengio corrected resampled t-test.
- `trend_*`, `handwriting.py`, `kg_*`, `vote_bot.py` and the other pair-building scripts belong to the FashionGraph system or to data collection. They are not needed to reproduce the paper's numbers.
- `outfit_mask.py` starts the next study (good / medium / bad outfit tiers from runway, RichWear and Chictopia). It cuts the person, the clothes and the scene apart with SegFormer (`mattmdjaga/segformer_b2_clothes`) and checks how well each variant gives away the photo's source: `segment`, `examples`, `probe`. It is not used in this paper.
