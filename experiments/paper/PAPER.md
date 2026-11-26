---
abstract: |
  How much pairwise fashion preference can be read from a frozen fashion
  encoder, and does it transfer? On the Surrey dataset we first repair
  the protocol: its images are 266 studio photographs, each altered into
  four body shapes, so image-level splits leak near-duplicates. With
  base-photograph-disjoint splits, converged fitting and a leave-one-out
  ceiling (nine annotators predicting the tenth: 0.676), a linear
  Bradley–Terry head on frozen Marqo-FashionSigLIP features predicts
  held-out votes at 0.645, and a counterfactual outfit/body
  factorisation built from the body-shape siblings at 0.654. Scores of
  four photo-aesthetics models are at chance (0.505–0.520), and a 7B
  vision–language judge answers by image position. Surrey taste is
  personal and low-rank: four numbers per annotator recover 88% of the
  gain of a full per-person model. The consensus does not transfer. On
  within-show runway pairs (one rater) and on 271 decisive votes from a
  five-person panel, the Surrey head scores 0.47 and 0.46; a head
  trained jointly with street-style data reaches 0.56 \[0.49, 0.63\],
  not distinguishable from chance. In a small pilot, what does transfer
  is the person (a personal head predicts held-out shows at 0.70) and
  the occasion (zero-shot image–occasion similarity predicts
  occasion-conditioned choices at 0.62). A frontier multimodal model
  agrees with individual people about as often as people agree with each
  other (0.60 vs. 0.57), but three instances agree with one another at
  0.85–0.89 and behave as one rater, not a panel. Machine fashion taste
  should be modelled as person- and context-conditioned; a consensus
  score learned on one dataset should not be presented as general taste.
author:
- |
  Andrii Kozlov  
  Leibniz Universität Hannover  
  <span style="color: red">`[email — set before submission]`</span>
title: "The Frozen Eye: What a Frozen Fashion Encoder Knows About Taste,
  and What Does Not Transfer"
---

# Introduction

Ask a stylist whether an outfit is good and they rarely give a number.
They say *right for a wedding, not for you*, or *good idea, wrong
shoes*: taste is a judgment about what a look is for and whose eye is
judging. Machine approaches nevertheless usually reduce it to one score,
either by regressing averaged ratings with an aesthetics model  or by
asking a vision–language model (VLM) for a verdict . We ask a narrower
and more testable question: *how much pairwise fashion preference can be
read linearly from a frozen fashion encoder, and how far does what is
learned travel?*

Answering it requires a careful protocol. Surrey , to our knowledge the
only public fashion dataset with per-annotator pairwise votes, consists
of 266 studio photographs, each digitally altered into four body shapes.
Under an image-level split, near-identical siblings (embedding cosine
$\approx 0.99$; every image’s nearest neighbour is a sibling) sit on
both sides of the split. An early-stopped solver makes full-dimensional
heads look worse than compressed ones, and a commonly used reference
value, the mean majority share (0.732 here), is not an accuracy: ten
coin flips already score 0.623 on it. An earlier internal version of
this study made all three mistakes.
Section <a href="#sec:protocol" data-reference-type="ref"
data-reference="sec:protocol">3</a> documents the corrected protocol and
how much each mistake inflated the results.

Surrey is also small, old and photographed in a uniform studio.
In-domain accuracy therefore says little about whether a learned “taste”
is useful elsewhere. We collected two small transfer sets, within-show
runway pairs and a team panel voting on runway, street and catalogue
photographs, and evaluate every model trained on Surrey against them.

#### Contributions.

1.  **A corrected protocol and ceiling for Surrey**
    (base-photograph-disjoint splits, converged fitting, a leave-one-out
    human ceiling), with a quantified audit of the inflation that
    image-level splits cause
    (Section <a href="#sec:protocol" data-reference-type="ref"
    data-reference="sec:protocol">3</a>).

2.  **A frozen-encoder analysis of pairwise fashion taste:** a linear
    head closes 75% of the gap from a photo-only floor to the human
    ceiling (82% with factorisation); a counterfactual factorisation
    exposes and removes a body-shape preference in the labels;
    photo-aesthetics scores carry no fashion signal; a 7B VLM judge’s
    verdicts are position bias
    (Sections <a href="#sec:encoder" data-reference-type="ref"
    data-reference="sec:encoder">4</a>–<a href="#sec:aesthetic" data-reference-type="ref"
    data-reference="sec:aesthetic">5</a>).

3.  **Taste as personal, low-rank and partly nameable**, with a
    population prior for new raters and a context benchmark that
    controls the text-only shortcut of an earlier design
    (Sections <a href="#sec:personal" data-reference-type="ref"
    data-reference="sec:personal">6</a>–<a href="#sec:context" data-reference-type="ref"
    data-reference="sec:context">7</a>).

4.  **A transfer study with a negative headline result:** the Surrey
    consensus does not transfer to runway, street or team judgments,
    while person-specific and occasion-conditioned models do in a small
    pilot; we also characterise a frontier multimodal model as a rater
    (Section <a href="#sec:transfer" data-reference-type="ref"
    data-reference="sec:transfer">8</a>).

All taste models are linear read-outs of frozen features and run on a
CPU in minutes. Code, the context benchmark and the derived results are
released <span style="color: red">\[URL\]</span>.

# Related work

#### Image aesthetics.

AVA  and AADB  frame aesthetics as a per-image score; NIMA , MUSIQ ,
TOPIQ  and the LAION aesthetic predictor  predict it from the
photograph. Because those images are judged as photographs, production
quality is part of the target. We use these models as the strongest
available “it is just the photograph” baseline and as candidate
encoders. A survey of aesthetics and personalisation in fashion is given
in .

#### Personalised aesthetics.

FLICKR-AES  and PARA  model per-user preference on general images as a
shared part plus a personal offset; recent work places a Gaussian prior
from other raters on read-outs of frozen VLM judges , and low-rank
reward models personalise language models with a few coordinates per
user . Our taste field
(Section <a href="#sec:personal" data-reference-type="ref"
data-reference="sec:personal">6</a>) borrows this structure. What
differs is the setting: pairwise fashion judgments, densely overlapping
annotators whose votes were never averaged, and a ceiling that bounds
what a non-personal model can reach.

#### Fashion aesthetics and fashionability.

Surrey  provides pairwise votes per annotator on studio images.
Fashion144k  relates Chictopia posts to crowd votes and shows that
social signals (followers) dominate them; we use it as a street-style
source and confirm the confound. AesRec  scores outfits along
professional dimensions with a VLM and validates against an expert
panel; other work tests whether multimodal LLMs share human aesthetic
sensitivity . None of these controls for the position of two images
shown to a VLM, a bias that is well documented for LLM judges .

#### Frozen features and concept read-outs.

Fashion-tuned image–text encoders such as FashionCLIP  and
Marqo-FashionSigLIP  are strong zero-shot retrieval models; we ask what
they encode about preference. Fine-tuning can distort pretrained
features when labels are scarce , which motivates linear read-outs.
SpLiCE  decomposes CLIP embeddings into sparse concepts; we apply the
idea to the weight vectors of taste models. Winoground  uses
counterbalanced quadruples so that neither modality alone can succeed;
our context benchmark adopts that design.

# Data, model and protocol

#### Surrey.

1,064 images in 120 configurations of body shape (apple, column,
hourglass, pear), top (five types) and bottom (six types); about 70,000
pairwise “which looks better” votes from ten annotators, plus expert
votes; 1,400 pairs were judged by all ten. The images are 266 base
studio photographs, each altered into four body shapes.

#### Encoder and head.

Marqo-FashionSigLIP , a SigLIP  model tuned on fashion image–text pairs,
is kept frozen; 768-d image embeddings $\phi(x)$ are computed once.
Every taste model is a Bradley–Terry utility 
$$u(x)=w^\top\phi(x),\qquad P(A\succ B)=\sigma\big(u(A)-u(B)\big),$$
fitted by Newton’s method to convergence with a small ridge penalty.

#### Protocol.

Test pairs contain only base photographs never seen in training (20%
held out, with all four siblings). Results are the mean $\pm$ s.d. over
ten such splits, and comparisons are paired by split. The primary metric
is accuracy on held-out *individual* votes. Secondary metrics are
agreement with the panel majority on ten-annotator pairs and the
Spearman correlation between a model’s utilities and the panel’s
Bradley–Terry ranking of unseen looks.

#### Reference points.

Table <a href="#tab:ceiling" data-reference-type="ref"
data-reference="tab:ceiling">1</a> lists human reference values. A model
that predicts one person’s vote without knowing the person cannot be
expected to beat the rest of the panel, so we use the leave-one-out
majority (nine annotators predicting the tenth, 0.676) as the ceiling
for non-personal models.

<div id="tab:ceiling">

| Quantity                                                                |     Value |
|:------------------------------------------------------------------------|----------:|
| two annotators agree on a pair                                          |     0.613 |
| **nine annotators predict the tenth (ceiling for non-personal models)** | **0.676** |
| item-level oracle: utilities fitted on the other nine                   |     0.686 |
| dataset expert vs. panel majority                                       |     0.716 |
| panel ranking, five annotators vs. the other five (Spearman)            |     0.728 |
| *mean majority share (not an accuracy; ten coin flips score 0.623)*     |   *0.732* |

Human reference points on Surrey (ten-annotator pairs).

</div>

#### Audit of the earlier protocol.

Table <a href="#tab:audit" data-reference-type="ref"
data-reference="tab:audit">2</a> shows how much each protocol choice
changes the numbers. The image-level split inflates every
embedding-based result by 3–5 points, and it inflates personal models
more than consensus models. The early-stopped solver produced an
apparent “low-rank” effect (0.603 for 768-d vs. 0.688 for PCA-256) that
disappears at convergence. Two further results from the earlier version
did not survive: a polarisation AUROC of 0.696 (0.601 without overlap
between training and scored pairs,
Section <a href="#sec:personal" data-reference-type="ref"
data-reference="sec:personal">6</a>) and a context benchmark that an
image-blind text prior solved at 0.76 and 1.00
(Section <a href="#sec:context" data-reference-type="ref"
data-reference="sec:context">7</a>).

<div id="tab:audit">

|                                | image-level split | base-photo split |
|:-------------------------------|------------------:|-----------------:|
| photo confounds (10 features)  |             0.575 |            0.543 |
| frozen head, PCA-256           |             0.682 |            0.642 |
| frozen head + dataset labels   |             0.691 |            0.650 |
| consensus model, per annotator |             0.676 |            0.635 |
| own per-annotator model        |             0.754 |            0.702 |
|                                |  gradient descent |        converged |
| frozen head, full 768-d        |             0.603 |            0.695 |

What the protocol changes. Accuracy on held-out individual votes;
image-level vs. base-photograph-disjoint splits; and gradient descent
(500 steps) vs. converged Newton on full 768-d features (image-level
split).

</div>

# How much taste is in a frozen encoder?

#### Counterfactual factorisation.

The four body-shape siblings of a base photograph differ only in the
body. We define the mean of the four sibling embeddings as the *outfit
code* and an image’s deviation from that mean as its *body code*,
project them to 128 and 32 principal components, and fit a utility that
is linear in both. The body code carries only 3.8% of the embedding
variance, yet a linear probe decodes body shape from it at 0.851
(four-way; 0.455 from the full embedding; chance 0.25). The encoder sees
the body; the outfit variance hides it.

#### Ladder.

Table <a href="#tab:ladder" data-reference-type="ref"
data-reference="tab:ladder">3</a> and
Figure <a href="#fig:ladder" data-reference-type="ref"
data-reference="fig:ladder">1</a> compare the frozen heads with
baselines built from ten hand-crafted photo features (brightness,
contrast, colourfulness , sharpness, framing and similar) and from the
dataset’s own garment and body labels. The plain frozen head reaches
0.645 and the factorised head 0.654, 0.022 below the ceiling. The
factorised head agrees with the panel majority on 0.761 of held-out
ten-annotator pairs, comparable to the dataset’s expert (0.716), but on
only about 50 such pairs per split, so this comparison is noisy. The
paired gain of factorisation is small on votes ($+0.008\pm0.009$) and
larger on the ranking of unseen looks ($+0.09$ Spearman).

<div id="tab:ladder">

| Model                             |                    votes | floor$\to$ceiling |   vs. majority |  $\rho$ ranking |
|:----------------------------------|-------------------------:|------------------:|---------------:|----------------:|
| photo confounds (10)              |          $0.551\pm0.027$ |                0% |          0.544 |           0.269 |
| body-shape label only             |          $0.585\pm0.008$ |               27% |          0.697 |           0.351 |
| body + top + bottom labels (15)   |          $0.599\pm0.015$ |               39% |          0.688 |           0.471 |
| confounds + labels                |          $0.617\pm0.014$ |               53% |          0.702 |           0.540 |
| frozen FashionSigLIP, linear head |          $0.645\pm0.024$ |               75% |          0.759 |           0.625 |
| **counterfactual factorisation**  | $\mathbf{0.654\pm0.022}$ |           **82%** |      **0.761** |       **0.711** |
| outfit code only (body-blind)     |                    0.627 |                   |                |                 |
| body code only                    |                    0.578 |                   |                |                 |
| human reference                   |                    0.676 |              100% | 0.716 (expert) | 0.728 (5 vs. 5) |

Predicting held-out votes on Surrey (base-photograph-disjoint, 10
splits). “Floor$\to$ceiling” is the share of the distance from the
photo-confound floor (0.551) to the human ceiling (0.676).

</div>

<figure id="fig:ladder">
![](figures/fig1_ladder.png)
<figcaption>Accuracy on held-out individual votes (mean <span
class="math inline">±</span> s.d. over 10 base-photograph-disjoint
splits). Dashed: nine annotators predicting the tenth.</figcaption>
</figure>

#### The labels contain a body preference.

Bradley–Terry utilities of the body-shape label alone are apple $-0.49$,
pear $-0.02$, hourglass $+0.25$, column $+0.26$; the body label by
itself predicts 0.585 of votes. Part of what a Surrey-trained “taste”
model learns is therefore a preference for body types. On pairs where
both images share a body shape, the body code is at chance (0.514) and
the outfit code alone reaches 0.626. For any deployed critic we use a
*body-blind* head: fitted on outfit codes and applied to a single image
after projecting out the body subspace. It loses three points overall
(0.609 vs. 0.641 for a comparable plain head) and none on same-body
pairs (0.616 vs. 0.616); the mean percentile per body shape moves from
0.37–0.58 to 0.48–0.51.

#### What the frozen features encode.

Fit and cut are linearly decodable from the frozen embedding (fitted
vs. loose top 0.938; bottom cut 0.801; skirt vs. trousers 1.00), whereas
a VLM rubric that rated “silhouette” gave the same score (8.5) to 383 of
400 looks. Statements in the earlier version that silhouette is not
decodable were an artefact of that rubric.

# Do aesthetics models or VLM judges see fashion taste?

<div id="tab:zoo">

| Encoder                       | trained for        |    head | fused gain | own score |   fit |   cut |
|:------------------------------|:-------------------|--------:|-----------:|----------:|------:|------:|
| FashionSigLIP                 | fashion image–text | $0.645$ |          — |         — | 0.938 | 0.801 |
| DINOv2 ViT-B/14               | self-supervised    | $0.630$ |   $+0.002$ |         — | 0.905 | 0.610 |
| OpenCLIP ViT-B/16             | general image–text | $0.622$ |   $+0.003$ |         — | 0.859 | 0.733 |
| SigLIP ViT-B/16               | general image–text | $0.621$ |   $+0.005$ |         — | 0.827 | 0.750 |
| NIMA (AVA)                    | photo aesthetics   | $0.595$ |   $-0.005$ |   $0.505$ | 0.632 | 0.552 |
| MUSIQ (AVA)                   | photo aesthetics   | $0.571$ |   $+0.005$ |   $0.520$ | 0.705 | 0.589 |
| LAION aesthetic               | photo aesthetics   | $0.556$ |    $0.000$ |   $0.507$ | 0.709 | 0.458 |
| TOPIQ-IAA                     | photo aesthetics   | $0.541$ |   $-0.016$ |   $0.515$ | 0.588 | 0.453 |
| Qwen2.5-VL-7B, rating distr.  | VLM                | $0.581$ |   $+0.003$ |   $0.571$ | 0.623 | 0.384 |

Frozen encoders as taste features (linear head, held-out votes), their
paired gain when fused with FashionSigLIP, and their own aesthetic score
as a single feature. Last two columns: decoding of top fit (chance 0.55)
and bottom cut (chance 0.38).

</div>

#### Aesthetics scores are at chance.

Table <a href="#tab:zoo" data-reference-type="ref"
data-reference="tab:zoo">4</a>: the scores of four models trained to
predict human aesthetic ratings predict fashion preference at
0.505–0.520 individually and 0.521 jointly, with rank correlations of
$-0.08$ to $+0.04$ with the panel ranking. Added to the ten photo
features they raise the floor from 0.551 to $0.580\pm0.020$, the
strongest photograph-only baseline we could build. Their features carry
less signal than any general-purpose encoder, and no encoder adds to
FashionSigLIP when fused (all paired gains within noise). The ordering
tracks how well an encoder encodes garments (last two columns), not
photographic quality. Fashion tuning is worth about two points over
general encoders of the same family. Surrey’s uniform studio photography
is a caveat: aesthetics models may have little to work with here, and in
less controlled photographs
(Section <a href="#sec:transfer" data-reference-type="ref"
data-reference="sec:transfer">8</a>) photographic quality and taste are
entangled.

#### A VLM as pairwise judge.

We asked Qwen2.5-VL-7B  which of two looks is more fashionable. It
answered “B” (the right-hand image) in 99.8% of 800 calls and changed
its pick when the images were swapped in 99.5% of 400 pairs; its written
verdict agrees with the panel majority at 0.501. The log-probability
margin, averaged over both orders, does carry signal: 0.672 against the
majority and 0.586 on individual votes, still below a linear head on
frozen features (0.759 and 0.645). Explicit verdicts from a small VLM
are therefore not a usable taste read-out without order averaging; even
with it they are weaker than a frozen encoder.

# Taste is personal, low-rank and partly nameable

#### Taste field.

We model a person $p$ as $$u(x\mid p)=\phi(x)^\top\big(w_0+U z_p\big),$$
with a consensus vector $w_0$, the top-$r$ directions $U$ along which
annotators depart from it (an SVD of per-person residual weights fitted
on training splits) and $r$ coordinates $z_p$.
Table <a href="#tab:field" data-reference-type="ref"
data-reference="tab:field">5</a>: someone else’s model predicts a person
at 0.594, the consensus at 0.653, and a person’s own full model at
0.711. A rank-3 field recovers 88% of that gain with four numbers per
person (0.704), above a hard assignment to $K{=}4$ clusters (0.695).
Per-person weight vectors are stable (cosine 0.94 between two halves of
one annotator’s data, 0.42 between annotators). Every personal row
exceeds the non-personal ceiling of 0.676, which is expected: the
ceiling bounds models that do not know who is voting.

<div id="tab:field">

| Model                   | parameters per person |                    votes | share of gain |
|:------------------------|----------------------:|-------------------------:|--------------:|
| someone else’s model    |                     — |          $0.594\pm0.019$ |             — |
| consensus               |                     0 |          $0.653\pm0.021$ |            0% |
| hard clusters, $K=3$    |            cluster id |          $0.685\pm0.018$ |           55% |
| hard clusters, $K=4$    |            cluster id |          $0.695\pm0.014$ |           73% |
| taste field, rank 2     |                     3 |          $0.695\pm0.015$ |           72% |
| **taste field, rank 3** |                 **4** | $\mathbf{0.704\pm0.015}$ |       **88%** |
| own full model          |                   160 |          $0.711\pm0.012$ |          100% |

Personal models on held-out votes (base-photo-disjoint). Share of gain
is relative to the consensus$\to$own-model gap.

</div>

#### Cold start.

For a new annotator, everything is learned from the other nine and the
offset $z$ gets a Gaussian prior estimated from them. Starting from the
consensus (0.635 under this leave-one-annotator-out setting), the prior
gives 0.642 after 10 votes, 0.658 after 80 and 0.669 after 160; fitting
the newcomer’s votes alone gives 0.527 after 10 and 0.619 after 160, and
assigning them to one of three clusters never helps (0.622–0.640). The
gain from the prior is real but slow: about three points needs on the
order of 150 votes. With only nine training annotators the prior itself
is estimated from very few people.

#### Naming the field.

We embed a vocabulary of 1,295 fashion concepts (garments, materials,
silhouettes, styles; taken from a fashion knowledge graph we built for a
separate system, and therefore noisy) with the encoder’s text tower and
compute modality-gap-centred cosines for every image. A Bradley–Terry
head on $k$ greedily selected concept activations reaches 0.574
($k{=}1$), 0.618 ($k{=}10$) and 0.631 ($k{=}40$), i.e. 71% and 84% of
the frozen head’s signal above the photo floor. The greedy picks behave
as basis vectors rather than names (they include “weft yarn” and product
names), so we name directions by correlation instead. The two largest
disagreement directions correlate with *miniskirt, tights, short
hemline* vs. *workwear, wide-leg pants, tailored* and with
*corset-inspired, fitted* vs. *oversized, relaxed, boxy*. The names were
produced without Surrey’s labels; the labels then confirm them: the
first direction separates skirts from trousers (label $R^2=0.59$) and
the second fitted from loose tops ($R^2=0.66$), while body shape
explains 2–3%. Annotators disagree about garments, not bodies. With ten
annotators the axes are interpretable; which annotators sit at each pole
is anecdotal.

#### Which pairs divide a panel.

On the 1,400 ten-annotator pairs, with five-fold cross-fitting over base
photographs, the consensus margin $-|\Delta u|$ separates split pairs
(majority $\le 6/10$) from near-unanimous ones ($\ge 8/10$) at AUROC
$0.635\pm0.008$. The spread of the ten personal predictions adds little
($+0.005$) and is mostly a mechanical effect of near-ties. The
reliability of the disagreement target itself is low (Spearman 0.20
between halves of the panel), which bounds any predictor.

# Context: occasion and season are read from the image

An earlier version of our context benchmark could be solved without the
image (0.76 and 1.00 with a text-only prior), because some context
phrases appeared only on the correct side. We rebuilt it as 4,200
counterbalanced quadruples (two catalogue images, two context phrases)
over seven context boundaries, drawn from the usage and season fields of
a public product catalogue ; each phrase appears equally often on both
sides, so an image-blind prior scores exactly 0.5 (measured). Following
Winoground  we report pair, text, image and group scores.

<div id="tab:context">

|                        |  $n$ |      pair |  text | image |     group |
|:-----------------------|-----:|----------:|------:|------:|----------:|
| chance                 |      |     0.500 | 0.250 | 0.250 |     0.167 |
| image-blind text prior | 4200 |     0.500 | 0.000 |     — |         — |
| FashionSigLIP, all     | 4200 | **0.847** | 0.712 | 0.532 | **0.465** |
| easy boundaries        | 1800 |     0.906 | 0.818 | 0.613 |     0.564 |
| hard boundaries        | 2400 |     0.803 | 0.632 | 0.472 |     0.390 |
| formal vs. athletic    |  600 |     0.936 | 0.872 | 0.713 |     0.665 |
| cold vs. mild          |  600 |     0.728 | 0.512 | 0.363 |     0.272 |

Counterbalanced context benchmark (frozen FashionSigLIP, zero-shot).

</div>

Table <a href="#tab:context" data-reference-type="ref"
data-reference="tab:context">6</a>: the encoder reads context from the
image (pair 0.847, group 0.465 vs. chance 0.167). Choosing the context
for a garment (text score 0.712) is much easier than choosing the
garment for a context (image score 0.532), because some garments sit
close to every context phrase. Occasion is read better than temperature.
This benchmark measures context recognition on catalogue images, not
whether context changes preference;
Section <a href="#sec:transfer" data-reference-type="ref"
data-reference="sec:transfer">8</a> gives first evidence on the latter.

# Does any of this transfer?

Surrey is one studio, one year (2014), one set of garments and ten
annotators. We test every Surrey-trained model on three kinds of new
judgments. All intervals are 95% cluster-bootstrap intervals over pairs;
accuracy is computed on decisive (left/right) votes.

## Within-show runway pilot

We sampled pairs of looks from the same runway show (2,221 looks, 11
houses, 44 shows), so that venue, lighting, photographer and casting are
constant: 180 general pairs, 90 pairs asked under two different
occasions, and 36 repeats with sides swapped. One rater (the author)
cast 396 votes, 27% of them ties, leaving 267 decisive votes. Held-out
numbers use shows not seen in fitting (five folds over shows). This is a
single-rater pilot and the rater designed the study; intervals for
$n\approx130$ are about $\pm0.08$.

- The Surrey head scores 0.474 \[0.41, 0.53\]; photo statistics 0.55.

- A personal head fitted on the rater’s votes from other shows scores
  0.70 on general pairs.

- Changing the occasion changes the choice in 46% of 56 decisive
  occasion pairs, while swapped repeats never change (20 decisive
  repeats). A zero-shot occasion fit, the cosine between look and
  occasion phrase, predicts occasion-conditioned votes at 0.62; adding
  it to the personal head gives 0.645.

## Team panel

Five members of the author’s team <span style="color: red">\[state
whether the author is among them\]</span> voted through a messaging bot
on pairs drawn from four sources: Vogue runway looks from different
houses (top-15 houses, 1991–2026) , Fashionpedia , Fashion144k  and
RichWear  street photographs. Pairs were matched in kind (FashionSigLIP
cosine between 0.55 and 0.85; street pairs within one gender
presentation). A share of pairs carried an occasion, and the options
were *left*, *right*, *can’t choose* and *both are bad*. We obtained 332
votes (runway 120, Fashionpedia 102, Fashion144k 69, RichWear 41): 271
decisive votes on 148 pairs, 43 ties and 18 “both bad”. Rater identities
are stored only as salted hashes.

#### Vote quality.

Two people agree on 0.572 of pairs (159 rater pairs; 0.595 without one
rater who was inconsistent on swapped repeats); a person agrees with the
majority of the others on 0.633 (79 votes), which we use as a rough
ceiling. Agreement varies strongly by source: 0.737 on Fashionpedia,
0.598 on runway, and 0.333 on Fashion144k (33 rater pairs), i.e. no
shared judgment at all on low-resolution street photographs from 2014.

#### Results.

Figure <a href="#fig:transfer" data-reference-type="ref"
data-reference="fig:transfer">2</a> and
Table <a href="#tab:transfer" data-reference-type="ref"
data-reference="tab:transfer">7</a>. The Surrey head predicts the team
at 0.461 \[0.39, 0.53\]. A head trained jointly on Surrey and street
popularity data (next subsection) reaches 0.557 \[0.49, 0.63\]; its
interval includes chance. Tuning a head on the team’s own votes does not
help: across variants evaluated with nested cross-validation over three
fold seeds, the best is within noise of the joint head (difference
$-0.018$ \[$-0.14$, $+0.05$\]). 148 pairs are too few to fit anything.
“Both are bad” is weakly associated with low head scores (AUROC 0.57,
$n=18$), and “can’t choose” is not explained by a small utility gap
(AUROC 0.47).

<figure id="fig:transfer">
![](figures/fig8_transfer.png)
<figcaption>Transfer off Surrey. Accuracy on decisive votes with 95%
cluster-bootstrap CIs, on the within-show runway pilot (one rater, 267
votes) and the team panel (five raters, 271 votes on 148 pairs). Grey
band: team agreement between two people (0.572) to a person vs. the rest
(0.633).</figcaption>
</figure>

<div id="tab:transfer">

| Predictor                            | runway pilot (1 rater, $n=267$) | team panel (5 raters, $n=271$)  |
|:-------------------------------------|:--------------------------------|:--------------------------------|
| Surrey head (consensus)              | 0.474 \[0.41, 0.53\]            | 0.461 \[0.39, 0.53\]            |
| joint head ($\lambda=0.5$)           | 0.540 \[0.48, 0.60\]            | 0.557 \[0.49, 0.63\]            |
| street ridge (Chictopia)             | 0.505 \[0.44, 0.57\]            | 0.539 \[0.47, 0.61\]            |
| head tuned on team votes (nested CV) | —                               | 0.539                           |
| personal head, other shows           | 0.70 (general pairs)            | —                               |
| zero-shot occasion fit               | 0.62 (occasion pairs)           | —                               |
| Claude rater, where it voted         | 0.61 \[0.55, 0.67\]             | 0.61 \[0.53, 0.69\] (77 pairs)  |
| human reference                      | —                               | 0.572 (pair) / 0.633 (vs. rest) |

Predicting new judgments with models trained elsewhere (decisive votes;
95% CIs).

</div>

## Street crowd votes and a joint head

Fashion144k  pairs Chictopia posts with crowd votes (48,050 posts;
14,467 test). Following its authors, popularity dominates: the poster’s
follower count alone gives Spearman $\rho=0.436$, a ridge on the frozen
embedding 0.351, both 0.474, and the embedding still predicts the
follower-corrected residual at 0.224. The Surrey head predicts the raw
crowd score at $\rho=0.063$. Studio pairwise taste and crowd
fashionability are different targets.

We therefore trained a joint body-blind head on Surrey votes and 181k
Chictopia pairs (posts with similar follower counts and a clear gap in
the follower-corrected score), weighting the street term by $\lambda$
(Table <a href="#tab:joint" data-reference-type="ref"
data-reference="tab:joint">8</a>). Street data are almost free on Surrey
up to $\lambda=0.25$; at $\lambda=0.5$ Surrey accuracy drops by 0.02 and
street correlation rises fourfold. This head is the best non-personal
predictor of the team, but still not significantly above chance there.

<div id="tab:joint">

| $\lambda$ |    Surrey votes | street $\rho$ (residual) | follower-matched street pairs |
|----------:|----------------:|-------------------------:|------------------------------:|
|         0 | $0.601\pm0.016$ |                    0.044 |                         0.516 |
|      0.25 | $0.602\pm0.016$ |                    0.148 |                         0.561 |
|       0.5 | $0.589\pm0.012$ |                    0.177 |                         0.576 |
|      0.75 | $0.579\pm0.017$ |                    0.194 |                         0.585 |
|         1 | $0.552\pm0.019$ |                    0.198 |                         0.589 |

Joint head: Surrey held-out accuracy vs. street generalisation as a
function of the street weight $\lambda$ (5 Surrey splits).

</div>

## A frontier multimodal model as a rater

Three independent instances of Claude <span style="color: red">\[exact
model version and date\]</span> rated side-by-side composites of the
same pairs (396 pilot votes each, plus 160 votes on team pairs), with a
fixed instruction <span style="color: red">\[prompt in
Appendix\]</span>. They never served as training labels for the reported
heads. Three findings, all on small samples:

- Each instance agrees with the pilot rater on 0.59–0.63 of 261 shared
  pairs and with team members on 0.600 (180 comparisons), within the
  range of human–human agreement (0.572–0.613 across our sets and
  Surrey).

- The instances agree with each other at 0.85–0.89, far above any pair
  of humans, they never use “can’t choose”, and their stated reason is
  most often the occasion (54 of 154), whereas people most often cite
  overall impression (21 of 88). They behave as one rater with a
  consistent taste, not as a panel.

- Used as a teacher (fine-tuning the frozen head toward their votes on
  the pilot shows only), one variant reached 0.583 \[0.51, 0.65\] on the
  team and 0.585 on the pilot’s held-out shows; a second variant reached
  0.535 on the team. We tried two variants and report both; the better
  one is a selected result and should be read as optimistic.

# Discussion

#### What the results support.

On a controlled dataset, a frozen fashion encoder contains most of what
a non-personal model can predict about pairwise preference, and it
contains it in a form that is partly nameable and clearly personal.
Models trained to predict photographic beauty do not. A small VLM’s
explicit verdict is dominated by position. These conclusions rest on ten
annotators and one dataset, but they are measured under a protocol whose
ceiling and leakage are explicit.

#### What they do not support.

The natural next claim, that the resulting head is a general taste
model, fails. A head that comes within 0.02–0.03 of the human ceiling on
Surrey is at or below chance on runway, team and street judgments, and
joint training with street data only moves it into an interval that
still includes chance. Two explanations are compatible with our data and
we cannot separate them: the Surrey consensus may be specific to its
garments, studio and annotators; and the new judgments may share too
little among people to be predictable by any consensus (team agreement
0.572, and none at all on Fashion144k). Both point the same way: a
single consensus “taste score” should not be presented to users as
general taste.

What did transfer in our pilot is person- and context-conditioned: a
personal head from the rater’s own votes (0.70) and a zero-shot occasion
fit (0.62), on a rater whose choice changed with the occasion in almost
half of the pairs. This matches the in-domain finding that the personal
part of taste is large and low-rank, and suggests that a practical
system should ask few questions of a new user and condition on occasion
rather than refine a consensus. The pilot has one rater, so this is a
hypothesis for a larger study, not a result.

#### What we tried that did not help.

We built a fashion knowledge graph of brands, designers, garments and
styles for a separate stylist system. Its only role here is as a source
of concept names
(Section <a href="#sec:personal" data-reference-type="ref"
data-reference="sec:personal">6</a>). Its edges did not help a temporal
model forecast runway concept trends (a temporal GNN with graph edges
was worse than one without: $-0.035\pm0.021$ in rank correlation, and a
linear model with a same-season lag beat both); we do not report the
system further. Fine-tuning heads on the team’s votes did not help (148
pairs). Neither did aesthetics features fused with fashion features.

#### Limitations.

- *Surrey is small and narrow:* ten annotators, 266 base photographs,
  one studio, 2014 garments, and digitally altered bodies whose realism
  we did not check. All in-domain numbers inherit this.

- *The transfer sets are small.* The pilot has one rater who is also the
  author; the team has five raters and 148 decisive pairs. Many
  intervals include chance, and we treat differences inside them as
  unresolved.

- *Pair sampling shapes difficulty.* Pairs were restricted to a
  mid-similarity band and, for runway, to different houses; other
  sampling would give other numbers.

- *LLM raters* were queried through an agent interface with composite
  images; their behaviour may change with model version, prompt and
  image layout, and they may share biases with the encoder family.

- *Concept names* come from a vocabulary of uneven quality; we validated
  only the axes that the dataset labels can check.

- *Selection.* Most analyses were planned after the audit, but the
  transfer section reflects decisions made while data were coming in
  (e.g. the joint head’s $\lambda$, the teacher variants). We report all
  variants we ran for the transfer predictors.

# Conclusion

A frozen fashion encoder, read linearly, predicts an unseen person’s
pairwise preference on Surrey nearly as well as the rest of the panel
does, without any fine-tuning, once the protocol stops leaking siblings
and the ceiling is measured correctly. The same evidence shows that this
consensus is not a portable notion of taste: it fails on runway, street
and team judgments, where people agree with each other little. What
remains promising is a model of taste conditioned on the person and the
occasion, which fits the in-domain structure and, in a small pilot,
transfers. We release the protocol, code and context benchmark so that
these claims can be checked on larger and more varied panels.

# Ethics and data

The team panel consisted of volunteers who knew how their votes would be
used; identities are stored only as salted hashes and no images of the
raters were collected <span style="color: red">\[confirm consent
wording\]</span>. Surrey is available from its authors; Fashionpedia is
released under CC BY 4.0; Fashion144k is for non-commercial research;
RichWear is obtained under an authorisation agreement; runway images are
used for research only and are not redistributed. Taste models can
encode body preferences, as
Section <a href="#sec:encoder" data-reference-type="ref"
data-reference="sec:encoder">4</a> shows for Surrey; any deployed critic
should be body-blind and should not be presented as an objective judge
of people.

# Reproducibility

Every number is produced by a script in the released repository with
results stored as JSON: protocol, ladder, encoders, personal models and
cold start (`taste_v2.py`, `embed_zoo.py`, `audit_checks.py`); VLM judge
(`vlm_judge.py`); naming (`name_directions.py`); polarisation
(`polarisation.py`); context (`context_v2.py`); runway pilot
(`runway_eval.py`); street and joint head (`street_fashionability.py`,
`street_taste_head.py`); team panel (`team_eval.py`); figures
(`make_figures.py`). Except for computing embeddings, all scripts run on
a CPU with NumPy in minutes.

# Acknowledgments

<span style="color: red">\[Advisor(s), team members who voted, compute.
Disclosure of AI assistance used for code and writing, as required by
the venue.\]</span>

<div class="thebibliography">

99

P. Aggarwal. Fashion product images dataset. Kaggle, 2019.
<https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset>.

S. Bai et al. Qwen2.5-VL technical report. arXiv:2502.13923, 2025.

U. Bhalla, A. Oesterling, S. Srinivas, F. P. Calmon, and H. Lakkaraju.
Interpreting CLIP with sparse linear concept embeddings (SpLiCE). In
*NeurIPS*, 2024.

A. Bose et al. LoRe: Personalizing LLMs via low-rank reward modeling.
2025. <span style="color: red">\[verify venue/arXiv id\]</span>

R. A. Bradley and M. E. Terry. Rank analysis of incomplete block
designs: I. The method of paired comparisons. *Biometrika*,
39(3/4):324–345, 1952.

C. Chen et al. TOPIQ: A top-down approach from semantics to distortions
for image quality assessment. *IEEE TIP*, 2024.

P. J. Chia et al. Contrastive language and vision learning of general
fashion concepts. *Scientific Reports*, 12, 2022.

U. Gaur and K. Mikolajczyk. Aesthetics based on fashion images. In
*ICPR*, 2014.

W. Gong and L. Khalid. Aesthetics, personalization and recommendation: A
survey on deep learning in fashion. arXiv:2101.08301, 2021.

D. Hasler and S. Süsstrunk. Measuring colourfulness in natural images.
In *SPIE Human Vision and Electronic Imaging*, 2003.

F.-H. Huang, H.-M. Lu, and Y.-W. Hsu. From street photos to fashion
trends: Leveraging user-provided noisy labels for fashion understanding.
*IEEE Access*, 2021. doi:10.1109/ACCESS.2021.3069245.

A. Jadhav, S. Beriwala, and B. Kim. Undertone: Personalizing frozen VLM
aesthetic judges from few ratings. arXiv:2609.27110, 2026.

M. Jia et al. Fashionpedia: Ontology, segmentation, and an attribute
localization dataset. In *ECCV*, 2020.

J. Ke, Q. Wang, Y. Wang, P. Milanfar, and F. Yang. MUSIQ: Multi-scale
image quality transformer. In *ICCV*, 2021.

S. Kong, X. Shen, Z. Lin, R. Mech, and C. Fowlkes. Photo aesthetics
ranking network with attributes and content adaptation. In *ECCV*, 2016.

A. Kumar, A. Raghunathan, R. Jones, T. Ma, and P. Liang. Fine-tuning can
distort pretrained features and underperform out-of-distribution. In
*ICLR*, 2022.

Marqo. Marqo-FashionSigLIP. Model release and technical report, 2024.
<https://huggingface.co/Marqo/marqo-fashionSigLIP>.

N. Murray, L. Marchesotti, and F. Perronnin. AVA: A large-scale database
for aesthetic visual analysis. In *CVPR*, 2012.

M. Oquab et al. DINOv2: Learning robust visual features without
supervision. *TMLR*, 2024.

J. Ren, X. Shen, Z. Lin, R. Mech, and D. J. Foran. Personalized image
aesthetics. In *ICCV*, 2017.

C. Schuhmann et al. LAION-5B: An open large-scale dataset for training
next generation image-text models. In *NeurIPS Datasets and Benchmarks*,
2022.

E. Simo-Serra, S. Fidler, F. Moreno-Noguer, and R. Urtasun.
Neuroaesthetics in fashion: Modeling the perception of fashionability.
In *CVPR*, 2015.

H. Talebi and P. Milanfar. NIMA: Neural image assessment. *IEEE TIP*,
27(8), 2018.

T. Thrush et al. Winoground: Probing vision and language models for
visio-linguistic compositionality. In *CVPR*, 2022.

T. Assi. Vogue runway top-15 houses, 512px. Hugging Face dataset
`tonyassi/vogue-runway-top15-512px`. <span style="color: red">\[verify
attribution\]</span>

Y. Yang et al. Personalized image aesthetics assessment with rich
attributes. In *CVPR*, 2022.

Y. Yao and Q. Zhuang. Do multimodal large language models have “good
taste”? An evaluation of MLLMs via the visual aesthetic sensitivity
test. In *PACLIC*, pages 413–418, 2025.

W. Ye, L. Li, M. Li, Y. Shen, K. Wang, and J. X. Huang. AesRec: A
dataset for aesthetics-aligned clothing outfit recommendation.
arXiv:2602.03416, 2026.

X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer. Sigmoid loss for
language image pre-training. In *ICCV*, 2023.

L. Zheng et al. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena.
In *NeurIPS Datasets and Benchmarks*, 2023.

</div>
