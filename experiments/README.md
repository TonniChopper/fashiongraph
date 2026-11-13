# Taste experiments

The confound-controlled taste study behind `paper/PAPER.md`. Nothing here touches the app.
All numbers and the reasoning behind them are in [`RESULTS_V2.md`](RESULTS_V2.md).

## Run

Run from the repository root. Everything after the embedding steps is numpy only.

```bash
# embeddings (torch; once)
python experiments/embed_surrey.py --surrey data/raw/surrey-aesthetics \
    --out data/embeddings/surrey_fashionsiglip.npz
python experiments/confound_baseline.py --surrey data/raw/surrey-aesthetics \
    --out experiments/out/confound_baseline            # photo-confound features + floor
python experiments/embed_zoo.py --models nima topiq_iaa_res50 musiq-ava laion_aes \
    timm:vit_base_patch14_dinov2.lvd142m timm:vit_base_patch16_siglip_384

# taste study (~10 min)
python experiments/taste_v2.py                     # ceilings, ladder, zoo, personal, fewshot
python experiments/polarisation.py                 # which pairs split the panel
python experiments/name_directions.py embed        # KG concept text embeddings (torch)
python experiments/name_directions.py name         # nameable share + named directions
python experiments/name_directions_check.py        # names vs Surrey labels
python experiments/audit_checks.py                 # why the v1 numbers were wrong

# VLM judge (Ollama >= 0.12.11, qwen2.5vl:7b; hours)
python experiments/vlm_judge.py pairs && python experiments/vlm_judge.py score

# context benchmark v2
python experiments/context_v2.py build && python experiments/context_v2.py eval

# figures for the paper
python experiments/make_figures.py
```

## Files

| Script | What it does | Output in `out/` |
|---|---|---|
| `taste_core.py` | data loading, base-photo split, Newton solver, factorisation, ceilings | — |
| `taste_v2.py` | ladder, encoder zoo, taste field, cold start | `taste_v2_results.json` |
| `confound_baseline.py` | ten photo statistics per image | `confound_baseline_*` |
| `embed_surrey.py`, `embed_zoo.py` | frozen embeddings (FashionSigLIP and others) | `data/embeddings/` |
| `vlm_judge.py` | VLM pairwise judge and 1–9 rating via log-probabilities | `vlm_*` |
| `name_directions.py`, `name_directions_check.py` | naming taste directions with the KG | `name_directions_*` |
| `context_v2.py`, `fpi_loader.py` | counterbalanced context benchmark | `context_quads.jsonl`, `context_v2_*` |
| `polarisation.py` | panel-split detector | `polarisation_results.json` |
| `audit_checks.py` | reproduces the v1 artefacts (sibling leak, solver, VLM scores, context prior) | `audit_checks_results.json` |
| `make_figures.py` | the seven paper figures | `paper/figures/` |

`out/context_benchmark*.jsonl` are the v1 context pairs, kept because `audit_checks.py` uses
them to show their text-prior problem. The v1 scripts were removed; they are in git history
(commit `9b310f2`).
