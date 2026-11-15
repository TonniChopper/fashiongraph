# Taste study — v2 protocol and results

Everything here is produced by `experiments/taste_v2.py` (numpy only, about ten minutes) and
stored in `experiments/out/taste_v2_results.json`. Encoders other than FashionSigLIP come from
`experiments/embed_zoo.py`. All numbers are mean ± sd over 10 splits; comparisons between
methods are paired by split.

```bash
python experiments/taste_v2.py                    # ceilings, ladder, zoo, personal, fewshot
python experiments/embed_zoo.py --models nima topiq_iaa_res50 musiq-ava \
    timm:vit_base_patch14_dinov2.lvd142m          # more encoders (needs torch; run on the M4)
```

## What changed against v1

| | v1 | v2 | why |
|---|---|---|---|
| split | over images | over **base photos** | Surrey is 266 studio photos × 4 digitally altered body shapes; siblings (cosine ≈ 0.99) leaked between train and test |
| solver | gradient descent, 500 steps | Newton, converged | GD stalled in 768-d (0.60 instead of 0.69), which looked like "low-rank signal" |
| ceiling | mean majority share, 0.732 | **leave-one-out majority, 0.676** | 0.732 is not an accuracy: ten coin flips already score 0.623 on it |
| seeds | 1 | 10, paired | sd between splits is 0.01–0.03 |

## 1. What a model can be expected to reach

| quantity | value |
|---|---:|
| two annotators agree on a pair | 0.613 |
| **nine annotators predict the tenth (leave-one-out majority)** | **0.676** |
| item-level oracle: utilities fitted on the other nine annotators | 0.686 |
| the dataset's own expert vs the panel majority | 0.716 |
| panel ranking of the 1,064 looks, five annotators vs the other five (Spearman) | 0.728 |

0.676 is the ceiling for any model that predicts one person's vote without knowing the person.

## 2. Ladder (held-out base photos)

| model | individual votes | floor→ceiling | vs panel majority | vs 8+/10 majority | ρ with panel ranking |
|---|---:|---:|---:|---:|---:|
| photo confounds (10) | 0.551 ± 0.027 | 0% | 0.544 | 0.568 | 0.269 |
| body-shape label only | 0.585 ± 0.008 | 27% | 0.697 | 0.738 | 0.351 |
| body + top + bottom labels (15) | 0.599 ± 0.015 | 39% | 0.688 | 0.749 | 0.471 |
| confounds + labels | 0.617 ± 0.014 | 53% | 0.702 | 0.757 | 0.540 |
| frozen FashionSigLIP, linear head | 0.645 ± 0.024 | 75% | 0.759 | 0.855 | 0.625 |
| **counterfactual factorisation (outfit ⊕ body)** | **0.654 ± 0.022** | **82%** | **0.761** | **0.854** | **0.711** |
| human reference | 0.676 | 100% | 0.716 (expert) | — | 0.728 (5 vs 5) |

Reading: with the encoder frozen, the factorised head predicts an individual vote within 0.02 of
how well nine people predict the tenth, agrees with the panel majority about as often as the
dataset's expert does (0.76 ± 0.05 on ~50 held-out pairs per split, against 0.716), and ranks
unseen looks about as well as half the panel ranks them for the other half. Paired gain of the factorisation over the plain head: +0.008 ± 0.009 on votes
(small), +0.09 on the ranking correlation.

### Counterfactual factorisation

Each base photo exists in four body shapes. The mean of the four sibling embeddings is the
**outfit code**; an image's deviation from that mean is its **body code** — a counterfactual
difference in which only the body changed.

* the body code is 3.8% of the embedding variance, yet body shape is decoded from it at 0.851
  (4-way; 0.455 from the full embedding, chance 0.25) — the encoder does see body shape, the
  outfit variance hides it;
* outfit code alone: 0.627 on votes and 0.626 on same-body pairs → a **body-blind** critic;
* body code alone: 0.578 overall and 0.514 on same-body pairs (chance, as it should be);
* Bradley-Terry utilities of the body-shape label: apple −0.49, pear −0.02, hourglass +0.25,
  column +0.26. Part of what a Surrey-trained "taste" head learns is a preference for body
  types; the outfit code is the read-out to ship in the stylist.

## 3. Encoder zoo: do aesthetic-specialised models carry fashion taste?

| frozen encoder | trained for | linear head | fused with FashionSigLIP (paired) | its own score alone | top fit | bottom cut |
|---|---|---:|---:|---:|---:|---:|
| FashionSigLIP | fashion image–text | 0.645 ± 0.024 | — | — | 0.938 | 0.801 |
| DINOv2 ViT-B/14 | self-supervised | 0.630 ± 0.024 | +0.002 ± 0.006 | — | 0.905 | 0.610 |
| OpenCLIP ViT-B/16 (LAION-400M) | general image–text | 0.622 ± 0.017 | +0.003 ± 0.007 | — | 0.859 | 0.733 |
| SigLIP ViT-B/16-384 | general image–text | 0.621 ± 0.017 | +0.005 ± 0.004 | — | 0.827 | 0.750 |
| NIMA (AVA) | photo aesthetics | 0.595 ± 0.029 | −0.005 ± 0.009 | 0.505 ± 0.035 | 0.632 | 0.552 |
| MUSIQ (AVA) | photo aesthetics | 0.571 ± 0.013 | +0.005 ± 0.010 | 0.520 ± 0.020 | 0.705 | 0.589 |
| LAION aesthetic predictor (16-d head) | photo aesthetics | 0.556 ± 0.033 | −0.000 ± 0.006 | 0.507 ± 0.019 | 0.709 | 0.458 |
| TOPIQ-IAA (AVA) | photo aesthetics | 0.541 ± 0.013 | −0.016 ± 0.010 | 0.515 ± 0.022 | 0.588 | 0.453 |
| Qwen2.5-VL-7B, rating distribution (9-d) | VLM judge | 0.581 ± 0.020 | +0.003 ± 0.007 | 0.571 ± 0.023 | 0.623 | 0.384 |

("top fit" = fitted vs loose top, chance 0.55; "bottom cut" = flared / fitted / straight, chance 0.38.)

* The **scores** of four models trained to predict human aesthetic ratings are at chance for
  fashion preference, one by one (0.505–0.520) and together (0.521 ± 0.022); their rank
  correlation with the panel's ranking is −0.08 to +0.04. Added to the ten hand confounds they
  lift the floor from 0.551 to **0.580 ± 0.020** — the strongest "it is just the photograph"
  model we can build. Against that floor the plain frozen head closes 68% of the distance to
  the human ceiling and the factorised head 77%.
* Their **features** carry less taste signal than any general encoder, and no encoder adds to
  FashionSigLIP when fused (all paired gains within noise). The ordering follows how well an
  encoder knows garments (last two columns), not how well it knows photographic beauty.
* Fashion tuning is worth about two points over general encoders of the same family
  (0.645 vs 0.621–0.630). DINOv2 reads fit almost as well as FashionSigLIP but not cut.
* So the transferable part of the aesthetics literature is its *modelling*, not its features:
  rating distributions instead of means (NIMA), a prior over raters for personalisation (PIAA).

### A local VLM as the judge (`experiments/vlm_judge.py`, Qwen2.5-VL-7B via Ollama)

| | value |
|---|---:|
| answers "B" (the right-hand look) | 99.8% of 800 calls |
| changes its pick when the two looks swap sides | 99.5% of 400 pairs |
| its written answer vs the panel majority | 0.501 |
| log-probability margin, averaged over both orders, vs the panel majority | **0.672** |
| same, predicting an individual vote | 0.586 |
| expected 1–9 rating per look (114 distinct values), as a single feature | 0.571; ρ = 0.31 with the panel ranking |

The judge's words are pure position bias; the signal is in the probabilities underneath, and
once the two orders are averaged it is real but weak — below the frozen encoder on both metrics
(0.645 on votes, 0.76 vs majority). This is the corrected version of the v1 rubric experiment:
"an explicit VLM verdict is a worse taste read-out than a linear head on a frozen fashion
encoder" survives, with the mechanism now visible. Cost: about 16 s per call on the M4.

## 4. Taste is personal — and low-rank (factorised features)

| model | parameters per person | held-out votes | share of the personalisation gain |
|---|---:|---:|---:|
| someone else's taste | — | 0.594 ± 0.019 | — |
| consensus | 0 | 0.653 ± 0.021 | 0% |
| hard personas, K = 3 | cluster id | 0.685 ± 0.018 | 55% |
| hard personas, K = 4 | cluster id | 0.695 ± 0.014 | 73% |
| taste field, rank 2 | 3 numbers | 0.695 ± 0.015 | 72% |
| **taste field, rank 3** | **4 numbers** | **0.704 ± 0.015** | **88%** |
| own full model | 160 weights | 0.711 ± 0.012 | 100% |

Taste field: `u(x | person) = φ(x)ᵀ (w₀ + U z)`, where `w₀` is the consensus vector, `U` the
top-r directions along which annotators depart from it, and `z` the person's coordinates.
Every personalised row is above the 0.676 non-personal ceiling. Sanity check that the vectors
are not noise: cosine between two halves of one annotator's data 0.94, between annotators 0.42.

## 5. A new person from k votes (everything else learned from the other nine)

| k votes | 0 | 10 | 20 | 40 | 80 | 160 | 640 |
|---|---:|---:|---:|---:|---:|---:|---:|
| population prior over people | 0.635 | 0.642 | 0.643 | 0.651 | 0.658 | 0.669 | 0.676 |
| pick one of 3 hard personas | 0.635 | 0.622 | 0.630 | 0.635 | 0.637 | 0.637 | 0.640 |
| their k votes alone | — | 0.527 | 0.538 | 0.564 | 0.591 | 0.619 | — |

Assigning a newcomer to a hard persona never beats the consensus by much; a prior over the ways
people differ does from the first ten votes, and needs ~160 to add three points.

## Method in one paragraph — the Counterfactual Taste Field

Frozen fashion encoder → counterfactual split into outfit and body codes → Bradley-Terry utility
that is linear in both, with a consensus vector plus a low-rank person offset → population prior
for cold start → body-blind read-out for deployment. Nothing is fine-tuned. What is ours: the
counterfactual factorisation from the dataset's sibling structure, the leave-one-out ceiling, and
the pairwise, confound-controlled setting. What is borrowed: a population prior over rater
weights on frozen features is established in personalised aesthetics assessment (Ren et al. 2017;
Undertone, 2026) and low-rank reward personalisation (LoRe, 2025) — cite them.

## Claims in the v1 paper that have to change

* "1,064 rendered looks" → 266 studio photographs in four digitally altered body shapes.
* "0.684, closes 70% of the gap to 0.732" → 0.645–0.654 against a 0.676 ceiling, 75–82%.
* "low-rank: full 768-d overfits" → remove; the converged full-dimensional head is as good as PCA-256.
* "silhouette is not decodable" → remove; the VLM gave `silhouette = 8.5` to 383 of 400 looks.
  Fit and cut are decoded at 0.80–0.94 from the frozen embedding.
* "VLM rubric scores below the confound floor" → replace by section 3: learned aesthetic scores
  at chance, and the pairwise VLM judge (0.586 on votes once position bias is averaged out).
* "personalised 0.763 exceeds the ceiling" → 0.711, and it does exceed the correct ceiling (0.676).
* "3 personas recover half the gain" → a rank-3 taste field recovers 88% with four numbers.
* context benchmark: add the image-blind baseline (0.76 easy, 1.00 hard) and counterbalance.

## 7. Context benchmark v2 (`experiments/context_v2.py`)

4,200 counterbalanced quads (image_hi, image_lo, ctx_hi, ctx_lo) from the product catalogue,
7 boundaries (3 easy, 4 hard), 600 quads each. Each context phrase appears equally often on
both sides, so an image-blind text prior scores exactly 0.500 (measured, not assumed).

| | n | pair | text | image | group |
|---|---:|---:|---:|---:|---:|
| random | | 0.500 | 0.250 | 0.250 | 0.167 |
| image-blind text prior | 4200 | 0.500 | 0.000 | | |
| FashionSigLIP, all | 4200 | **0.847** | 0.712 | 0.532 | **0.465** |
| easy boundaries | 1800 | 0.906 | 0.818 | 0.613 | 0.564 |
| hard boundaries | 2400 | 0.803 | 0.632 | 0.472 | 0.390 |
| formal vs athletic | 600 | 0.936 | 0.872 | 0.713 | 0.665 |
| formal vs casual | 600 | 0.876 | 0.752 | 0.583 | 0.493 |
| cold vs mild | 600 | 0.728 | 0.512 | 0.363 | 0.272 |

* The context signal survives the control that v1 lacked: 0.847 per image against a text prior
  of exactly 0.5, and 0.465 on the strict group score (chance 0.167).
* Choosing the context for a garment (text 0.712) is much easier than choosing the garment for
  a context (image 0.532): some garments sit close to every occasion phrase, a per-image offset
  the pair score cannot see.
* Occasion is read better than temperature; grading within a temperature range (cold vs mild)
  is the weakest boundary.

## 8. Naming the taste field (`experiments/name_directions.py`, `name_directions_check.py`)

Vocabulary: 1,295 concepts from the FashionGraph KG (garments, materials, silhouettes,
aesthetics, trends, …), embedded with the same encoder's text tower; image activations are
modality-gap-centred cosines.

**How much of the consensus is nameable.** Logistic BT head on k concept activations, greedy
forward selection, base-disjoint splits (frozen head 0.645, hand-confound floor 0.551):

| k concepts | 1 | 3 | 5 | 10 | 20 | 40 |
|---|---:|---:|---:|---:|---:|---:|
| accuracy | 0.574 | 0.599 | 0.608 | 0.618 | 0.624 | 0.631 |
| share of the frozen signal above the floor | 25% | 51% | 61% | 71% | 77% | 84% |

Greedy picks behave as basis vectors, not as names (they include "weft yarn", brand and
product names), so names below come from correlations, not from the selection order.

**Names, checked against the dataset's own labels.** The names were produced without access to
Surrey's garment labels; the labels then test them (standardised mean difference of the
direction score per label; R² of the score on all labels / on body shape only):

| | named poles (KG concepts most correlated) | what the labels say | R² labels | R² body |
|---|---|---|---:|---:|
| consensus | + elegant, feminine, details-oriented, high heels; − oversized, loose | ruffled top +0.87, loose top −0.59 | 0.23 | 0.06 |
| direction 1 (28%) | miniskirt, tights, short hemline ↔ workwear, wide-leg pants, tailored | skirts +0.5…+0.9 vs trousers −1.0…−0.05 | 0.59 | 0.02 |
| direction 2 (25%) | corset-inspired, fitted, feminine ↔ oversized, relaxed, boxy | fitted / ruffled tops +0.4…+0.9 vs loose −0.9 | 0.66 | 0.03 |
| direction 3 (13%) | extravagance, statement, skirt-and-jacket suits ↔ minimalism, trousers | loose jacket +0.71, fitted skirt +0.94; fitted top −0.66 | 0.36 | 0.07 |

* The two main axes on which the ten annotators disagree are **skirt vs trousers** and
  **fitted vs loose**, and the KG vocabulary names both correctly without seeing the labels.
* People disagree about garments, not bodies: body shape explains 2–7% of each disagreement
  direction. The consensus carries a little more body preference (6%), which the body-blind
  outfit head removes.
* Caveat: with ten annotators, which three people sit at each pole is anecdotal; report the
  axes, not the people.

## 9. Which pairs will divide a panel (`experiments/polarisation.py`)

1,400 pairs judged by all ten; disagreement = 1 − |2s − 1|. Five-fold cross-fitting over base
photos: every pair is predicted by a model that never saw it, its images or their siblings.
Split = majority ≤ 6/10 (478 pairs), near-unanimous = ≥ 8/10 (619). Target reliability:
five annotators vs the other five, Spearman 0.20 → a predictor can reach about 0.58 at most.

| predictor | Spearman with disagreement | AUROC split vs unanimous | AUROC, v1 threshold (< 7/10) |
|---|---:|---:|---:|
| consensus margin −\|Δφ·w₀\| | 0.252 ± 0.012 | **0.635 ± 0.008** | 0.601 ± 0.007 |
| field spread (sd of ten personal predictions) | 0.202 ± 0.011 | 0.614 ± 0.008 | 0.591 ± 0.008 |
| field spread in logits | 0.029 ± 0.012 | 0.524 ± 0.009 | 0.524 ± 0.009 |
| margin + spread (rank sum) | 0.255 ± 0.012 | 0.640 ± 0.009 | 0.609 ± 0.008 |
| confound-only margin | 0.048 ± 0.011 | 0.524 ± 0.008 | 0.512 ± 0.007 |
| embedding distance | 0.037 ± 0.008 | 0.523 ± 0.005 | 0.516 ± 0.005 |

* v1 reported AUC 0.696 with a consensus vector trained on a random pair split that overlapped
  the scored pairs; leak-free, the same definition gives 0.601.
* The field's spread does not beat the margin (paired −0.021 AUROC); adding it gives
  +0.005 ± 0.004. Most of the spread is the mechanical effect of near-ties (in logits it is near
  chance); a small residual remains (partial Spearman 0.095 given the margin).

## 10. The head shipped in the stylist (`fg/vision/aesthetics.py`, `fg/training/train_taste_head.py`)

At inference there are no siblings, so the deployed head is fitted on outfit codes (PCA-200)
and scores a single image after projecting out the body subspace (top 32 directions of the
body codes). Held-out base photos, 5 splits:

| head | all votes | same-body pairs | mean percentile apple / column / hourglass / pear |
|---|---:|---:|---|
| plain frozen head (PCA-200) | 0.641 | 0.616 | 0.37 / 0.58 / 0.54 / 0.51 |
| old MLP `aesthetic_head.npz` (in-sample) | — | — | 0.36 / 0.57 / 0.55 / 0.52 |
| **body-blind taste head** | 0.609 ± 0.026 | 0.616 ± 0.037 | 0.48 / 0.49 / 0.49 / 0.51 |

Same accuracy where only the garments differ; the three points lost overall are the body
preference in the votes, which the stylist should not inherit.

## 11. Part 3 pilot: runway pairs within one show (`runway_pairs.py`, `runway_vote.py`, `runway_eval.py`)

396 votes per rater on 2,221 local runway looks (11 houses, 44 shows): 180 general pairs, 90 pairs
asked under two different occasions, 36 repeats with sides swapped. Pairs never cross shows, so
venue, light, photographer and casting are constant. Raters: one person (the author) and three
independent Claude agents viewing side-by-side composites (reported separately, never pooled
with people). Held-out numbers are on shows not used for fitting (5 folds over shows).

| | andrii | claude-a | claude-b | claude-c |
|---|---:|---:|---:|---:|
| ties | 27% | 0% | 0% | 0% |
| share "left" | 0.505 | 0.528 | 0.533 | 0.538 |
| consistent on repeats | 1.00 (20 decisive) | 1.00 (36) | 1.00 (36) | 0.86 (36) |
| choice changes when the occasion changes | 46% (56) | 33% (90) | 36% (90) | 44% (90) |
| Surrey taste head, no runway training | 0.48 | 0.56 | 0.55 | 0.56 |
| photo statistics, other shows | 0.55 | 0.43 | 0.53 | 0.53 |
| personal head on the frozen embedding, other shows | **0.70** | 0.72 | 0.68 | 0.69 |
| occasion fit cos(look, occasion), no training, occasion votes | **0.62** | 0.68 | 0.64 | 0.67 |

Agreement on the same pairs (ties excluded): andrii with the agents 0.59 / 0.63 / 0.61 (261
pairs) — about what two Surrey annotators share (0.61); the agents with each other 0.85–0.89.

* Within one show photography carries nothing (0.43–0.55), as designed.
* A person's own taste transfers across shows at 0.70 from ~200 votes; the Surrey head does not
  transfer to runway (0.48).
* The occasion changes a person's choice in almost half of the pairs while plain repeats never
  change; a zero-training occasion fit predicts those votes at 0.62. This is the first data on
  which the context term of the taste field can be fitted.
* Three Claude raters behave like one: their mutual agreement (0.85–0.89) is far above human
  agreement, while each agrees with the person about as much as two humans agree. Model raters
  are useful as a pilot and as a comparison, not as a panel.
* One person, n ≈ 290 decisive votes: intervals are about ±0.06–0.08.

## 12. Designer handwriting on the runway archive (`experiments/handwriting.py`, `fg/vision/runway_archive.py`)

Vogue top-15 (87,547 looks) + the local runway set (2,221) = 89,718 looks, 1,720 shows, 22 houses,
1991–2026. Held out: every show of a house in a given year (5 folds), so a menswear show cannot
give away the women's show of the same season. Frozen FashionSigLIP, no fine-tuning.

| method | top-1 | top-3 | top-5 |
|---|---:|---:|---:|
| chance / largest house | 0.045 / 0.114 | | |
| nearest house centroid ("mirror node") | 0.488 | 0.719 | 0.828 |
| k-NN vote, 25 looks (old RunwayLinker) | 0.614 | 0.815 | 0.881 |
| **linear head, PCA-256** | **0.661** | **0.850** | **0.911** |
| linear head, whole show (scores averaged) | 0.759 | 0.898 | 0.941 |
| (class-balanced head) | 0.630 | 0.814 | 0.881 |

Era from one look: median year of the 25 nearest looks — off by 2.4 years on average, right
decade 75%, within 3 years 79% (ridge on the year: 2.5 years, 74%, 68%).

Per house (linear, top-1): Chanel 0.88, Ralph Lauren 0.85, Calvin Klein 0.80, Versace 0.77, Armani
0.68 … Louis Vuitton 0.48; the seven houses with only 3–4 recent shows in the local set are
almost never recognised (0.0–0.37 even with class balancing): handwriting needs history.

Shipped: `python -m fg.vision.runway_archive build` merges the archive into one index and fits a
numpy designer head (softmax temperature fitted on held-out house-years, held-out top-1 0.62);
`RunwayLinker` uses it automatically and now also returns an era ("late 1990s (≈1998)", range,
closest shows). This replaces the paper's 11-house designer result (top-1 ≈ 0.41, 4.6× chance)
with 0.66 over 22 houses (≈15× chance).

## 13. Temporal multimodal KG from the Vogue archive (`fg/kg/temporal.py`)

197-concept visual vocabulary (silhouettes, garments, materials, colours/prints, details,
aesthetics), read from every look as a zero-shot cosine with the concept's text embedding
(modality gap removed), z-scored per concept and averaged per show (1,677 shows).

Written to the KG (`source = vision:vogue_top15`, removable with `temporal remove`): 1,676
collection nodes (`part_of` brand, `from_era` decade, 5 most expressed concepts), 114 house
signatures (`brand known_for concept`), tables `concept_trend` (concept × house × year, 86,877 rows)
and `house_signature` (house × decade, 484 rows). Examples of signatures, read from photos only:
Chanel — tweed, crochet, beading, drop waist, quilted fabric, chain belt; McQueen — avant-garde,
gothic, corset, punk, baroque, victorian; Balenciaga — boxy, hoodie, oversized, puffer jacket;
Prada — nylon, cotton poplin, colour blocking, loafers. Market shift 2008–13 → 2018–23: up —
maximalism, oversized, streetwear, logomania, athleisure; down — fitted, sheath, slim, evening
glamour, cocktail dress.

**Handwriting in KG words.** A house head on the 197 concept activations alone (class-balanced):
top-1 0.541 / top-3 0.746, against 0.630 / 0.814 for the same head on the full embedding — the
words carry most of the recognition, which is what lets the stylist explain an attribution
("reads as Prada ≈2020: hoodie, shorts, neon colours, linen").

**Does the graph help forecast trends? No.** Two rolling-origin backtests, refitted every year:

*Year-ahead, per house and concept* (`trend_backtest.py`, test 2006–2023): own history ρ = 0.41
(mostly regression to the mean: the house's long-run mean alone gives 0.36), + market 0.42,
+ KG neighbours +0.000, + visual co-occurrence neighbours +0.001. Market-level year-ahead change:
ρ = 0.22 ± 0.28. Only 74 of the 197 concepts are KG nodes (100 links among them).

*Season-ahead, market level, temporal GNN* (`trend_gnn.py`, `fg/models/temporal_gnn.py`, test
seasons 2010–2023, 2 seeds):

| model | MAE / persistence | ρ predicted vs actual change |
|---|---:|---:|
| same season last year | 0.503 | 0.837 |
| **ridge (last season, same season a year ago, recent and long-run mean)** | **0.461** | **0.850** |
| temporal GNN, no edges | 0.535 | 0.824 |
| temporal GNN, KG edges | 0.597 | 0.790 (paired −0.035 ± 0.021) |
| temporal GNN, visual edges | 0.708 | 0.742 (paired −0.082 ± 0.034) |

Season-to-season change is mostly the spring/fall cycle; a linear model with a same-season lag
beats the GNN, and message passing over KG or co-occurrence edges makes it worse. The temporal
KG is useful for description and explanation (signatures, eras, movers), not for forecasting.

## 14. Styling vocabulary: techniques, garment details, styling moves (`fg/vision/styling.py`, `experiments/styling_eval.py`)

344 detectors on the frozen FashionSigLIP embedding, three layers: 24 curated stylist techniques (unions of
Fashionpedia labels), 260 Fashionpedia garment details (every informative attribute/category with ≥ 80 images),
60 unlabelled styling moves (layering, half-tuck, popped collar, tonal dressing, print mixing, hair, makeup…).
Fashionpedia, 46,781 images, 80/20 split; probes are balanced logistic on PCA-256.

| layer | n | zero-shot AUROC | probe AUROC | probe AUROC ≥ 0.8 |
|---|---|---|---|---|
| techniques | 24 | 0.814 | 0.902 | 24/24 |
| details | 260 | 0.843 | 0.925 | 259/260 |

* The encoder already "knows" most of the vocabulary from text alone; probes add ~0.09 AUROC. The gap is
  largest for fit and waistline, which the text side barely encodes: tight 0.51 → 0.86, dropped waist 0.40 → 0.82,
  high waist 0.66 → 0.86. Easiest: hood 0.98, off-shoulder 0.97, lapels 0.97; hardest detail: embossed 0.70.
* Average precision is much lower than AUROC for rare techniques (pleats AP 0.30 at 5% prevalence): the
  detectors rank well but fire with false positives — the stylist gets them as hints with probabilities.
* Moves have no labels: zero-shot, calibrated to fire on ~2–3% of Fashionpedia images. **Unvalidated.**
* Runway archive → KG: 85 house `known_for` triples (source `vision:styling`), 153,768 `technique_trend` rows
  (entry × house × year). Signatures read sensibly: Calvin Klein minimal ×2.44, half-tuck, no-makeup makeup;
  Hermès half-tuck ×1.9, cuffed hems, tonal; Balenciaga hood ×1.86, sunglasses, oversized-top/slim-bottom;
  Fendi peplum, quilting, the bag as accent; Saint Laurent all-black, smoky eye; Gucci maximal, print mixing.

## 15. Transfer to ordinary people: Chictopia votes (`experiments/street_fashionability.py`)

Fashion144k (48,050 posts downloaded; train+valid 33,583, test 14,467). Target: the crowd's fashionability vote.

| predictor | Spearman ρ | AUROC top vs bottom 30% |
|---|---|---|
| fans only | 0.436 | 0.760 |
| embedding (ridge, PCA-256) | 0.351 | 0.711 |
| embedding + fans | 0.474 | 0.779 |
| embedding → residual beyond fans | 0.224 | — |
| Surrey taste head, zero-shot | 0.063 | 0.532 |
| 344 styling detectors | 0.300 | 0.683 |
| — techniques only / details only / moves only | 0.126 / 0.285 / 0.215 | 0.577 / 0.675 / 0.635 |

* Popularity is the biggest single signal (the social confound again); the look still carries real
  information beyond it (ρ 0.22 against the residual).
* The Surrey head barely transfers to street photos (ρ 0.06): lab pairwise taste on standardised shots
  is not crowd fashionability on Chictopia.
* The interpretable vocabulary recovers ~85% of what the raw embedding gets (0.300 vs 0.351), but no single
  technique matters much on its own (|ρ| ≤ 0.08 vs the residual): fashionability here is a combination, not a trick.

## 16. One taste head for studio and street (`experiments/street_taste_head.py`)

Joint body-blind Bradley-Terry head: Surrey pairwise votes + Chictopia pairs (train posts with similar fans,
|Δfanlog| < 0.25, and a clear gap in the popularity-removed score, |Δresidual| > 1.5; 181k pairs). Shared space:
Surrey body subspace projected out, PCA-200 over both sources. Street weight λ swept; 5 Surrey splits.

| λ (street weight) | Surrey held-out acc | street ρ vs residual | ρ vs raw score | fan-matched street pairs acc |
|---|---|---|---|---|
| 0 (Surrey only, shared space) | 0.601 ± 0.016 | 0.044 | 0.072 | 0.516 |
| 0.25 | 0.602 ± 0.016 | 0.148 | 0.229 | 0.561 |
| **0.5 (shipped)** | 0.589 ± 0.012 | 0.177 | 0.269 | 0.576 |
| 0.75 | 0.579 ± 0.017 | 0.194 | 0.290 | 0.585 |
| 1 (street only) | 0.552 ± 0.019 | 0.198 | 0.294 | 0.589 |

* Previous shipped head (Surrey only, its own space): 0.609 ± 0.026 on the same splits.
* Up to λ = 0.25 street training is free on Surrey; λ = 0.5 costs ~0.02 on studio pairs and gains 4× on the
  street. Shipped at 0.5 because the stylist reviews ordinary people's photos (Surrey-only head kept as
  `taste_head.surrey.npz`). Still body-blind: mean percentile per Surrey body shape spread 0.007 (was 0.010).
* Ceiling for comparison: a pointwise ridge on the embedding against the residual reaches ρ 0.224 (§15).
* Percentile reference is now the street train posts: "better than X% of real street-style looks".
