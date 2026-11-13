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
