---
abstract: |
  How much pairwise fashion preference can a frozen fashion encoder read
  out, and is in-domain accuracy evidence of general taste? On Surrey,
  the public fashion dataset with per-annotator pairwise votes,
  image-level splits leak body-shape copies of the same photograph, and
  a commonly reported reference value is not an accuracy. Under a
  base-photograph-disjoint protocol with a leave-one-out human ceiling
  of 0.676, a linear Bradley–Terry head on frozen Marqo-FashionSigLIP
  features predicts held-out individual votes at 0.645; kernel heads do
  not improve on it, and photo-aesthetics scores are at chance on these
  uniform studio images. The votes also encode a preference among
  digitally altered body shapes, which a sibling-based projection
  removes. We then ask whether the Surrey head keeps its accuracy on new
  judgments: within-show runway pairs from one rater, and 271 decisive
  votes from a five-person panel. It does not (panel: 0.46, 95% CI
  \[0.39, 0.53\], against 0.56–0.61 expected under proportional
  transfer). With this sample only effects above about 0.60 are
  detectable, so weak transfer cannot be excluded. A rater’s own model
  generalises across fashion houses (0.71 \[0.63, 0.79\]), and a
  zero-shot occasion score predicts occasion-conditioned choices (0.62
  \[0.54, 0.70\]), but both come from one rater. A frontier multimodal
  model agrees with people as often as people agree with each other on
  the same pairs, while three of its instances agree with each other far
  more than any two people. In-domain accuracy on Surrey should
  therefore not be reported as evidence of general machine taste.
author:
- |
  Andrii Kozlov  
  Leibniz Universität Hannover  
  <span style="color: red">`[email — set before submission]`</span>
title: |
  The Frozen Eye: Reading Fashion Taste from a Frozen Encoder,  
  and Why In-Domain Accuracy Is Not General Taste
---

# Introduction

Ask a stylist whether an outfit is good and they rarely give a number:
they say *right for a wedding, not for you*. Machine approaches
nevertheless usually reduce taste to one score, regressed from averaged
ratings  or requested from a vision–language model (VLM) . Such scores
are typically validated on held-out images from the dataset they were
trained on. This paper asks what that kind of validation can and cannot
establish.

We study it on Surrey , the public fashion dataset with per-annotator
pairwise votes, using the simplest model that could work: a linear
Bradley–Terry read-out of a frozen fashion encoder. The question has two
halves. *In domain*, how much preference is linearly readable, once the
evaluation is free of leakage and read against a human ceiling? *Out of
domain*, does a model with high in-domain accuracy keep it on new images
and new people?

#### Contributions.

1.  **A leakage-free protocol for Surrey.** Surrey’s 1,064 images are
    266 studio photographs, each digitally altered into four body
    shapes. We split by base photograph, fit to convergence, read
    results against a leave-one-out human ceiling, test differences with
    a resampling-corrected test, and quantify how much an image-level
    split inflates results
    (Section <a href="#sec:protocol" data-reference-type="ref"
    data-reference="sec:protocol">3</a>).

2.  **An in-domain analysis of a frozen encoder.** A linear head comes
    within 0.03 of the ceiling, and nonlinear heads do not help.
    Photo-aesthetics scores carry no signal on these images, and a small
    VLM’s verdicts are position bias. The votes contain a body-shape
    preference, which a sibling-based projection provably removes.
    Annotator differences are low-dimensional for the ten annotators
    observed, but a basis estimated without a person explains only half
    of their individuality
    (Sections <a href="#sec:encoder" data-reference-type="ref"
    data-reference="sec:encoder">4</a>–<a href="#sec:personal" data-reference-type="ref"
    data-reference="sec:personal">5</a>).

3.  **A transfer test with explicit power.** The Surrey head does not
    keep its in-domain accuracy on runway or panel judgments; we state
    what the sample can and cannot exclude. A person’s own model and an
    occasion score generalise in a one-rater pilot, and a frontier
    multimodal model is characterised as a rater
    (Section <a href="#sec:transfer" data-reference-type="ref"
    data-reference="sec:transfer">6</a>).

All models are linear or kernel read-outs of frozen features and run on
a CPU in minutes. Code, derived results and the protocol are released
<span style="color: red">\[URL\]</span>.

# Related work

#### Datasets of fashion preference.

Surrey  provides pairwise votes per annotator on studio images.
Fashion144k  links Chictopia posts to crowd votes and shows that
follower counts dominate them. Hirakawa et al.  build pairwise judgments
of how well outfits from the WEAR app suit their wearers and use them to
evaluate GPT-4V. Fashionpedia-Taste  asks subjects why they like or
dislike a fashion image. AesRec  attaches VLM-generated aesthetic scores
to an outfit recommendation dataset. Outfit compatibility datasets such
as Polyvore  and POG  model which items go together rather than which
look a person prefers. Surrey is the only one of these we could obtain
that combines fashion images with per-annotator pairwise votes. This is
why it anchors our in-domain study, and also why our transfer sets had
to be collected.

#### Image aesthetics.

AVA  and AADB  frame aesthetics as a per-image score. NIMA , MUSIQ ,
TOPIQ  and the LAION aesthetic predictor  predict that score from the
photograph, so production quality is part of their target. We use them
as a photograph-only baseline. A survey of aesthetics and
personalisation in fashion is given in .

#### Personalised aesthetics.

FLICKR-AES  and PARA  model a shared preference plus a personal offset.
A Gaussian prior from other raters has been placed on read-outs of
frozen VLM judges , and low-rank reward models personalise language
models . Our personal models borrow this structure.

#### Models as judges.

LLM judges show strong position bias . Multimodal models have been
compared with human aesthetic sensitivity  and with fashion judgments .
We report the position behaviour of both judges we use.

#### Frozen features.

Fine-tuning can distort pretrained features when labels are scarce .
Fashion-tuned encoders such as FashionCLIP  and Marqo-FashionSigLIP  are
strong at zero-shot retrieval; we ask what they encode about preference.

# Data, model and protocol

#### Surrey.

The dataset has 1,064 images in 120 configurations of body shape (apple,
column, hourglass, pear), top (five types) and bottom (six types). About
70,000 pairwise “which looks better” votes come from ten annotators;
1,400 pairs were judged by all ten. The images are 266 base studio
photographs, each altered into four body shapes. Every image’s nearest
neighbour in embedding space is one of its siblings (median cosine
0.989).

#### Encoder and head.

Marqo-FashionSigLIP , a SigLIP  model tuned on fashion image–text pairs,
is kept frozen, and 768-d image embeddings $\phi(x)$ are computed once.
Every taste model is a Bradley–Terry utility 
$$u(x)=w^\top\phi(x),\qquad P(A\succ B)=\sigma\big(u(A)-u(B)\big),$$
fitted by Newton’s method to convergence with a small ridge penalty,
after a PCA fitted on training images.

#### Protocol.

Test pairs contain only base photographs never seen in training: 20% are
held out, together with all four of their siblings. Results are the mean
$\pm$ s.d. over ten such random splits. Because the splits overlap,
their spread understates uncertainty, so we compare methods with the
corrected resampled $t$-test of Nadeau and Bengio . For the frozen head
the corrected 95% half-width is $\pm0.029$. The primary metric is
accuracy on held-out *individual* votes.

#### Reference points.

Table <a href="#tab:ceiling" data-reference-type="ref"
data-reference="tab:ceiling">1</a> lists human reference values. A model
that does not know who is voting cannot be expected to beat the rest of
the panel. We therefore use the leave-one-out majority, nine annotators
predicting the tenth (0.676), as the reference ceiling for non-personal
models. It is an estimate from noisy votes, not a hard bound: an
item-level oracle fitted on the other nine reaches 0.686.

<div id="tab:ceiling">

| Quantity                                                                       |     Value |
|:-------------------------------------------------------------------------------|----------:|
| two annotators agree on a pair                                                 |     0.613 |
| **nine annotators predict the tenth (reference ceiling, non-personal models)** | **0.676** |
| item-level oracle: utilities fitted on the other nine                          |     0.686 |
| dataset expert vs. panel majority                                              |     0.716 |
| panel ranking, five annotators vs. the other five (Spearman)                   |     0.728 |
| *mean majority share (not an accuracy: ten coin flips score 0.623)*            |   *0.732* |

Human reference points on Surrey (ten-annotator pairs).

</div>

#### How much the protocol matters.

Table <a href="#tab:audit" data-reference-type="ref"
data-reference="tab:audit">2</a> compares image-level and
base-photograph splits. The image-level split inflates every
embedding-based result by 3–5 points, personal models more than
consensus models. An early-stopped solver also creates an apparent
advantage of compressed features (0.603 for 768-d vs. 0.688 for PCA-256)
that disappears at convergence.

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

What the protocol changes (accuracy on held-out individual votes).
Bottom row: gradient descent (500 steps) vs. converged Newton on full
768-d features, image-level split.

</div>

#### Which “consensus”?

Four consensus numbers appear in this paper. Each answers a different
question, and Table <a href="#tab:consensus" data-reference-type="ref"
data-reference="tab:consensus">3</a> fixes their definitions.

<div id="tab:consensus">

| Name                   | Setting                                                                                                  |        Acc. |
|:-----------------------|:---------------------------------------------------------------------------------------------------------|------------:|
| frozen head            | PCA-256; all annotators’ votes pooled for training and test; 10 splits                                   |       0.645 |
| consensus (all ten)    | factorised 160-d features; trained on all ten, accuracy averaged per annotator                           |       0.653 |
| consensus (other nine) | as above, but trained without the annotator being predicted                                              |       0.635 |
| body-blind head        | body subspace projected out, PCA-200, 5 splits (Section <a href="#sec:encoder" data-reference-type="ref" 
                          data-reference="sec:encoder">4</a>)                                                                       | 0.601–0.609 |

Consensus models used in the paper. All are non-personal Bradley–Terry
heads on frozen features, evaluated on held-out base photographs.

</div>

# What a frozen encoder reads in domain

#### Ladder.

Table <a href="#tab:ladder" data-reference-type="ref"
data-reference="tab:ladder">4</a> and
Figure <a href="#fig:ladder" data-reference-type="ref"
data-reference="fig:ladder">1</a> compare the frozen head with
baselines. One baseline uses ten hand-crafted photo features
(brightness, contrast, colourfulness , sharpness, framing and similar);
another uses the dataset’s own garment and body labels. The frozen head
reaches $0.645\pm0.024$, 0.031 below the reference ceiling. How much of
the floor-to-ceiling distance this “closes” depends on the floor: 76%
from the photo features, 68% from photo features plus aesthetics scores,
and 48% from photo features plus the dataset labels. We therefore report
accuracies rather than gap percentages.

#### Nonlinear heads.

Random-Fourier-feature kernel heads (1,024 features, three bandwidths,
two penalties) do not improve on the linear head: every variant is
0.02–0.13 below it, paired by split, and adding the kernel features to
the linear ones adds nothing. With about 850 distinct training images
per split, a nonlinear read-out has little to exploit. Our claims are
about *linear* readability; fine-tuning and other encoders are left open
(Section <a href="#sec:discussion" data-reference-type="ref"
data-reference="sec:discussion">7</a>).

<div id="tab:ladder">

| Model                                        |           votes |   vs. majority |  $\rho$ ranking |
|:---------------------------------------------|----------------:|---------------:|----------------:|
| photo confounds (10)                         | $0.551\pm0.027$ |          0.544 |           0.269 |
| photo confounds + four aesthetics scores     | $0.580\pm0.020$ |              — |               — |
| body-shape label only                        | $0.585\pm0.008$ |          0.697 |           0.351 |
| body + top + bottom labels (15)              | $0.599\pm0.015$ |          0.688 |           0.471 |
| confounds + labels                           | $0.617\pm0.014$ |          0.702 |           0.540 |
| frozen FashionSigLIP, linear head            | $0.645\pm0.024$ |          0.759 |           0.625 |
| outfit/body factorisation                    | $0.654\pm0.022$ |          0.761 |           0.711 |
| reference: nine annotators predict the tenth |           0.676 | 0.716 (expert) | 0.728 (5 vs. 5) |

Predicting held-out votes on Surrey (base-photograph-disjoint, 10
splits). “vs. majority”: agreement with the panel majority on about 50
held-out ten-annotator pairs per split. $\rho$: Spearman correlation
with the panel’s ranking of unseen looks.

</div>

<figure id="fig:ladder">
![](figures/fig1_ladder.png)
<figcaption>Accuracy on held-out individual votes (mean <span
class="math inline">±</span> s.d. over 10 base-photograph-disjoint
splits). Dashed line: nine annotators predicting the tenth.</figcaption>
</figure>

#### Outfit/body factorisation.

The four siblings of a base photograph differ only in the rendered body.
We call the mean of their embeddings the *outfit code* and an image’s
deviation from that mean its *body code*. Both are projected by PCA (200
and 32 dimensions), and the utility is linear in both. On votes the
factorisation adds $+0.008$ over the plain head (corrected $t=1.39$,
$p\approx0.17$), which is not significant. The paired gain on the
ranking of unseen looks is larger ($+0.09$ Spearman) but untested. The
factorisation is useful mainly as an instrument: it isolates the body.

#### The votes contain a body preference.

The body code carries 3.8% of the embedding variance. A linear probe at
equal dimensionality decodes the four-way body shape from it at 0.831,
against 0.362 from the full embedding (PCA-32; 0.853 vs. 0.517 at
PCA-256; chance 0.25; insensitive to the ridge penalty). The body-shape
label alone predicts 0.585 of votes, with Bradley–Terry utilities apple
$-0.49$, pear $-0.02$, hourglass $+0.25$, column $+0.26$. Because the
bodies are digital alterations of one photograph, this may reflect
editing artefacts or how garments sit on the altered figure rather than
a preference for real body types. Either way, a “taste” model trained on
these votes learns it.

The *body-blind* head removes it. It is fitted on outfit codes and
applied to a single image after projecting out the top 32 directions of
the body codes. After this projection, body shape is no longer decodable
(0.240–0.246, chance 0.25). The head loses three points overall (0.609
vs. 0.641 for a comparable plain head) and none on pairs that share a
body shape (0.616 vs. 0.616).

#### Photo-aesthetics models and a small VLM judge.

Table <a href="#tab:zoo" data-reference-type="ref"
data-reference="tab:zoo">5</a> compares encoders. On their own, the
scores of four photo-aesthetics models predict votes at 0.505–0.520.
Their features carry less signal than any general encoder, and no
encoder adds to FashionSigLIP when fused. This is expected on uniform
studio photographs, where these models have little photographic
variation to score. The result shows that photographic quality does not
explain Surrey votes, not that these models lack fashion knowledge in
general.

We also asked Qwen2.5-VL-7B  which of two looks is more fashionable. It
answered “B” (the right-hand image) in 99.8% of 800 calls, and its
verdicts agree with the panel majority at 0.501. Its log-probability
margin, averaged over both orders, predicts individual votes at 0.586,
below the frozen head. This is a result about one small open model given
two images; it is not a result about VLM judges in general
(Section <a href="#sec:transfer" data-reference-type="ref"
data-reference="sec:transfer">6</a> reports a frontier model).

<div id="tab:zoo">

| Encoder                       | trained for        |  head | fused gain | own score |   fit |   cut |
|:------------------------------|:-------------------|------:|-----------:|----------:|------:|------:|
| FashionSigLIP                 | fashion image–text | 0.645 |          — |         — | 0.938 | 0.801 |
| DINOv2 ViT-B/14               | self-supervised    | 0.630 |   $+0.002$ |         — | 0.905 | 0.610 |
| OpenCLIP ViT-B/16             | general image–text | 0.622 |   $+0.003$ |         — | 0.859 | 0.733 |
| SigLIP ViT-B/16               | general image–text | 0.621 |   $+0.005$ |         — | 0.827 | 0.750 |
| NIMA (AVA)                    | photo aesthetics   | 0.595 |   $-0.005$ |     0.505 | 0.632 | 0.552 |
| MUSIQ (AVA)                   | photo aesthetics   | 0.571 |   $+0.005$ |     0.520 | 0.705 | 0.589 |
| LAION aesthetic               | photo aesthetics   | 0.556 |    $0.000$ |     0.507 | 0.709 | 0.458 |
| TOPIQ-IAA                     | photo aesthetics   | 0.541 |   $-0.016$ |     0.515 | 0.588 | 0.453 |
| Qwen2.5-VL-7B, rating distr.  | VLM                | 0.581 |   $+0.003$ |     0.571 | 0.623 | 0.384 |

Frozen encoders as taste features: linear head on held-out votes, paired
gain when fused with FashionSigLIP, and the encoder’s own aesthetic
score as a single feature. Last two columns: decoding of top fit (chance
0.55) and bottom cut (chance 0.38).

</div>

# Annotator differences

#### Taste field.

We model annotator $p$ as $u(x\mid p)=\phi(x)^\top(w_0+Uz_p)$ on the
160-d factorised features (outfit 128, body 32). Here $w_0$ is a
consensus vector, the columns of $U$ are the top-$r$ directions of
per-annotator residual weights, and annotator $p$ has $r+1$ free
numbers: a weight on $w_0$ and $r$ coordinates. The basis $U$ can be
estimated with or without the annotator being predicted. Both use only
training pairs, but they answer different questions
(Table <a href="#tab:field" data-reference-type="ref"
data-reference="tab:field">6</a>).

<div id="tab:field">

|                              |                           |       |                           |       |
|:-----------------------------|--------------------------:|------:|--------------------------:|------:|
|                              | basis includes the person |       | basis from the other nine |       |
| Model                        |                     votes | share |                     votes | share |
| consensus                    |                     0.653 |   24% |                     0.635 |    0% |
| rank 1 (2 numbers)           |                     0.676 |   54% |                     0.641 |    8% |
| rank 2 (3 numbers)           |                     0.695 |   79% |                     0.666 |   41% |
| rank 3 (4 numbers)           |                     0.704 |   91% |                     0.673 |   50% |
| rank 4 (5 numbers)           |                     0.707 |   95% |                     0.675 |   53% |
| own full model (160 weights) |                     0.711 |  100% |                     0.711 |  100% |

Personal models on held-out votes (10 splits). Share of gain is relative
to the gap from the consensus trained without the person (0.635) to the
person’s own 160-d model (0.711).

</div>

*Describing the ten known annotators*, four numbers each recover most of
the personal gain. *For a new person*, whose directions of departure
were not used to build $U$, the same four numbers recover only half.
With nine annotators to estimate $U$, we cannot claim that population
taste is low-rank. We can claim that these ten annotators differ along a
few directions, and that a basis from nine others transfers to the tenth
only in part.

#### Cold start.

With a Gaussian prior on $z$ estimated from the other nine, a new
annotator moves from 0.635 (consensus) to 0.642 after 10 votes, 0.658
after 80 and 0.669 after 160. Fitting their votes alone gives 0.527
after 10 and 0.619 after 160. The prior helps, but slowly.

#### What the main directions are.

We embed 1,295 fashion concept names with the encoder’s text tower.
These come from a concept vocabulary we compiled earlier and include
noisy entries such as product names. We name directions by their most
correlated concepts. The two largest disagreement directions correlate
with *miniskirt, tights, short hemline* vs. *workwear, wide-leg pants,
tailored*, and with *corset-inspired, fitted* vs. *oversized, relaxed,
boxy*. The names were produced without Surrey’s labels, which then
confirm them: the first direction separates skirts from trousers (label
$R^2=0.59$), the second fitted from loose tops ($R^2=0.66$), and body
shape explains 2–3%. Ten annotators disagree mostly about garments, not
bodies.

# Does the Surrey head keep its accuracy on new judgments?

#### Design and power.

We collected two small sets of new judgments (details below). Intervals
are 95% cluster-bootstrap intervals over pairs, and accuracy is computed
on decisive (left/right) votes. On the panel set (271 votes, 148 pairs)
the standard error of an accuracy is about 0.035. With 80% power at
$\alpha=0.05$, only accuracies above about 0.60 are distinguishable from
chance. This is close to the panel’s own person-versus-rest agreement
(0.633), so the set cannot separate weak transfer from none. It can test
a sharper hypothesis. The Surrey head realises 82% of the margin between
chance and the human reference in domain ($(0.645-0.5)/(0.676-0.5)$). If
it transferred proportionally, it should reach $0.5+0.82\,(c-0.5)$ on
the panel. Here $c$ is the panel’s human reference: 0.559 if $c$ is
person–person agreement (0.572), and 0.610 if $c$ is person-versus-rest
agreement (0.633).

## Team panel

Five members of the author’s team <span style="color: red">\[state
whether the author is among them\]</span> voted through a messaging bot.
Pairs came from four sources: Vogue runway looks from different houses ,
Fashionpedia , and Fashion144k  and RichWear  street photographs. A
share of pairs carried an occasion. The options were *left*, *right*,
*can’t choose* and *both are bad*. We obtained 332 votes: 271 decisive
votes on 148 pairs, 43 ties and 18 “both bad”. Rater identities are
stored only as salted hashes.

Two people agree on 0.572 of pairs, and a person agrees with the
majority of the others on 0.633. Agreement varies by source: 0.737 on
Fashionpedia, 0.598 on runway, and 0.333 on Fashion144k, i.e. no shared
judgment on low-resolution street photographs from 2014.

#### Results

(Figure <a href="#fig:transfer" data-reference-type="ref"
data-reference="fig:transfer">2</a>,
Table <a href="#tab:transfer" data-reference-type="ref"
data-reference="tab:transfer">7</a>).

- *Surrey head.* It scores 0.461 \[0.39, 0.53\] ($p=0.27$ against
  chance). The correlation between its utility gap and the vote is
  $r=0.01$, so there is no evidence of an inverted sign. The upper end
  of the interval lies below both proportional-transfer predictions
  (0.559 and 0.610): the in-domain accuracy does not carry over. Whether
  a smaller effect survives is undetermined.

- *Joint head.* A head trained jointly on Surrey and street popularity
  data (Section <a href="#sec:street" data-reference-type="ref"
  data-reference="sec:street">6.3</a>) scores 0.557 \[0.49, 0.63\]
  ($p=0.12$). It is neither distinguishable from chance nor from
  proportional transfer.

- *Heads tuned on the panel’s own votes.* Nested cross-validation over
  three fold seeds gives no improvement over the joint head (difference
  $-0.018$ \[$-0.14$, $+0.05$\]); 148 pairs are too few to fit anything.

#### Is the pair sampling to blame?

Panel pairs were restricted to FashionSigLIP cosines between 0.55 and
0.85, i.e. selected in the encoder’s own space. Surrey pairs already lie
in this band: 93% of them do (median cosine 0.656), and in domain the
frozen head is as accurate inside the band as overall (0.643 vs. 0.645).
On the panel, accuracy does not depend on pair similarity (Surrey head
0.44 / 0.51 / 0.43 across cosine terciles; joint head 0.58 / 0.57 /
0.52). The band is therefore not what separates the two settings. We
could not test unrestricted random pairs, which would need new votes.

<figure id="fig:transfer">
![](figures/fig8_transfer.png)
<figcaption>Accuracy on decisive votes with 95% cluster-bootstrap CIs,
on the within-show runway pilot (one rater, 267 votes) and the team
panel (five raters, 271 votes on 148 pairs). Grey band: panel agreement
between two people (0.572) to a person vs. the rest (0.633). Under
proportional transfer the Surrey head would reach 0.56–0.61 on the
panel.</figcaption>
</figure>

<div id="tab:transfer">

| Predictor                                      | runway pilot (1 rater)          | team panel (5 raters, 271 votes)  |
|:-----------------------------------------------|:--------------------------------|:----------------------------------|
| *trained elsewhere*                            |                                 |                                   |
| Surrey head                                    | 0.474 \[0.41, 0.53\], $n=267$   | 0.461 \[0.39, 0.53\]              |
| joint head (Surrey + Chictopia, $\lambda=0.5$) | 0.540 \[0.48, 0.60\], $n=267$   | 0.557 \[0.49, 0.63\]              |
| street ridge (Chictopia)                       | 0.505 \[0.44, 0.57\], $n=267$   | 0.539 \[0.47, 0.61\]              |
| *same rater, other houses / zero-shot context* |                                 |                                   |
| personal head, leave-one-house-out             | 0.715 \[0.63, 0.79\], $n=123$   | —                                 |
| occasion score (zero-shot)                     | 0.623 \[0.54, 0.70\], $n=138$   | —                                 |
| *model as rater*                               |                                 |                                   |
| Claude, agreement with people                  | 0.59–0.63 per instance, $n=261$ | 0.598 \[0.52, 0.67\] (same pairs) |
| people, agreement with each other              | —                               | 0.573 \[0.48, 0.67\] (same pairs) |

Predicting new judgments (decisive votes; 95% CIs). The pilot rater is
the author.

</div>

## Within-show runway pilot

We sampled pairs of looks from the same runway show (2,221 looks, 11
houses, 44 shows), so that venue, lighting and casting are constant.
There were 180 general pairs, 90 pairs asked under two occasions, and 36
repeats with sides swapped. One rater, the author, cast 396 votes. 27%
were ties, leaving 123 decisive general and 138 decisive occasion votes.
The Surrey head scores 0.474 \[0.41, 0.53\] and the joint head 0.540
\[0.48, 0.60\].

#### Within-person generalisation.

A personal head fitted on the rater’s own votes predicts held-out
general pairs. Accuracy is 0.683 with show-level folds, 0.707 with
house-level folds (means over ten fold assignments), and 0.715 \[0.63,
0.79\] when each house is held out in turn. This is not transfer from
Surrey. It shows that one person’s preferences generalise across fashion
houses and that the frozen features carry what is needed.

#### Occasion.

Changing the occasion changed the rater’s choice in 46% \[34, 59\] of 56
pairs with two decisive answers, while 20 decisive swapped repeats never
changed. The rater may have remembered repeats, so this control is weak.
A zero-shot occasion score, the cosine between the look’s embedding and
the occasion phrase, predicts occasion-conditioned votes at 0.623
\[0.54, 0.70\] (Wilson interval, votes treated as independent).

Both results rest on one rater who designed the study, and should be
read as hypotheses for a larger panel.

## Street crowd votes and a joint head

Fashion144k  pairs Chictopia posts with crowd votes (48,050 posts;
14,467 test). Popularity dominates. The poster’s follower count alone
gives Spearman $\rho=0.436$ with the votes; a ridge on the frozen
embedding gives 0.351; both together give 0.474. The embedding still
predicts the follower-corrected residual at 0.224, while the Surrey head
predicts the raw crowd score at $\rho=0.063$.

A joint body-blind head on Surrey votes plus 181k Chictopia pairs
(similar follower counts, clear residual gap) trades the two targets.
With street weight $\lambda=0$, 0.25, 0.5 and 1, Surrey accuracy is
0.601, 0.602, 0.589 and 0.552, and street residual $\rho$ is 0.044,
0.148, 0.177 and 0.198.

## A frontier multimodal model as a rater

Three independent instances of Claude <span style="color: red">\[exact
model version and date\]</span> rated side-by-side composites of the
pilot pairs (396 votes each) and cast 160 votes on panel pairs, using a
fixed instruction
(Appendix <a href="#app:prompt" data-reference-type="ref"
data-reference="app:prompt">11</a>). Their votes were never used to
train the reported heads.

- *Position.* Unlike the 7B model, they do not answer by position: on 36
  swapped repeats each, they were consistent in 100%, 100% and 86% of
  cases, and chose the left image in 53–54% of votes.

- *Agreement.* On panel pairs where at least two people and Claude
  voted, Claude agrees with a person on 0.598 \[0.52, 0.67\] of
  comparisons, and two people agree on 0.573 \[0.48, 0.67\]. The two are
  indistinguishable. With the pilot rater, the instances agree on
  0.59–0.63 of 261 pairs.

- *One rater, not a panel.* The instances agree with each other on
  0.85–0.89 of pairs, never answer “can’t choose”, and most often cite
  the occasion as decisive (54 of 154 reasons), whereas people cite
  overall impression (21 of 88). They behave as one rater with a
  consistent taste.

In an exploratory use as a teacher, we fine-tuned the frozen head toward
Claude’s pilot votes. Of the two variants we tried, one reached 0.583
\[0.51, 0.65\] on the panel and the other 0.535, so we draw no
conclusion.

# Discussion and limitations

#### What the evidence supports.

On Surrey, under a leakage-free protocol, a linear read-out of a frozen
fashion encoder predicts an unseen annotator’s pairwise choice nearly as
well as the rest of the panel does. It is not improved by nonlinear
heads and not explained by photographic quality. The same votes contain
a body-shape preference that a deployed critic must remove, and this can
be done verifiably. The model does not keep its in-domain accuracy on
runway or panel judgments, where people also agree with each other much
less.

#### What it does not support.

We have not shown that the Surrey consensus has *no* value out of
domain: our transfer sets can detect only effects near the human
reference. Nor can we separate two explanations: the Surrey consensus
may be specific to its garments, studio and annotators, or the new
judgments may share too little between people for any consensus to
predict them. The practical implication holds under either: in-domain
accuracy on Surrey is not evidence of general machine taste. The person-
and occasion-conditioned results are suggestive, not established.

#### Limitations.

- *Surrey is small and narrow:* ten annotators, 266 base photographs,
  one studio, 2014 garments, and digitally altered bodies whose realism
  we did not check. The reference ceiling is itself estimated from noisy
  votes.

- *Model scope.* We study one fashion encoder with linear and kernel
  heads, plus a small set of other frozen encoders. We do not fine-tune
  and do not test newer encoders such as SigLIP 2 or DINOv3. Statements
  about what the encoder “knows” mean what is linearly readable from it.

- *Transfer sets are small.* The pilot has one rater, who is also the
  author; the panel has five raters and 148 decisive pairs. Pairs were
  sampled within a similarity band and, for runway, across houses.

- *Model raters* were queried through an agent interface with composite
  images. Their behaviour may change with model version, prompt and
  layout.

- *Analysis decisions.* The transfer analyses were shaped while votes
  were coming in (the joint head’s $\lambda$, teacher variants, the
  checks in this version). We report every variant we ran.

# Conclusion

Measured without leakage and against a human reference, a frozen fashion
encoder carries most of what a non-personal linear model can predict
about pairwise preference on Surrey. That accuracy does not survive a
change of images and people, and our data cannot say whether anything
smaller does. We recommend that machine fashion taste be evaluated on
judgments from outside the training distribution, with power stated, and
that person and occasion be treated as part of the model rather than as
noise around a consensus.

# Ethics and data

The team panel consisted of volunteers who knew how their votes would be
used. Identities are stored only as salted hashes, and no images of the
raters were collected <span style="color: red">\[confirm consent
wording\]</span>. Surrey is available from its authors; Fashionpedia is
released under CC BY 4.0; Fashion144k is for non-commercial research;
RichWear is obtained under an authorisation agreement; runway images are
used for research only and are not redistributed. Taste models can
encode body preferences, as
Section <a href="#sec:encoder" data-reference-type="ref"
data-reference="sec:encoder">4</a> shows. A deployed critic should be
body-blind and should not be presented as an objective judge of people.

# Reproducibility

Every number is produced by a script in the released repository, with
results stored as JSON:

- protocol, ladder, encoders, personal models and cold start:
  `taste_v2.py`, `embed_zoo.py`, `audit_checks.py`;

- the checks added in this version (corrected tests, kernel heads, body
  decodability, sampling band, leave-one-out basis, power, house-level
  folds): `review_checks.py`;

- VLM judge: `vlm_judge.py`;

- naming: `name_directions.py`;

- runway pilot: `runway_eval.py`;

- street data and joint head: `street_fashionability.py`,
  `street_taste_head.py`;

- team panel: `team_eval.py`;

- context benchmark: `context_v2.py`; polarisation: `polarisation.py`.

Except for computing embeddings, all scripts run on a CPU with NumPy in
minutes.

# Acknowledgments

<span style="color: red">\[Advisor(s), team members who voted, compute.
Disclosure of AI assistance used for code and writing, as required by
the venue.\]</span>

# Auxiliary result: context recognition

An earlier version of our context benchmark could be solved without the
image (0.76 and 1.00 with a text-only prior). We rebuilt it as 4,200
counterbalanced quadruples (two catalogue images, two context phrases)
over seven usage and season boundaries from a public product catalogue .
Each phrase appears equally often on both sides, so an image-blind prior
scores exactly 0.5. Following Winoground , we report pair, text, image
and group scores. Zero-shot FashionSigLIP reaches a pair score of 0.847,
text 0.712, image 0.532 and group 0.465 (chance 0.5 / 0.25 / 0.25 /
0.167). Easy boundaries (e.g. formal vs. athletic, pair 0.936) are read
better than temperature grades (cold vs. mild, 0.728). This measures
zero-shot recognition of catalogue tags, not human preference. We did
not compare with general-purpose encoders here, so it says nothing about
the value of fashion tuning.

# Auxiliary result: which pairs divide the panel

On the 1,400 ten-annotator pairs, with five-fold cross-fitting over base
photographs, the consensus margin separates split pairs (majority
$\le 6/10$) from near-unanimous ones ($\ge 8/10$) at AUROC
$0.635\pm0.008$. The spread of personal predictions adds $+0.005$. The
reliability of the disagreement target is low (Spearman 0.20 between
halves of the panel), so little is predictable here. An earlier estimate
of 0.696 used training pairs that overlapped the scored pairs; without
the overlap it is 0.601.

# Rating instruction for model raters

<span style="color: red">\[Insert the exact instruction, image layout
and decoding settings used for the Claude raters.\]</span>

<div class="thebibliography">

99

P. Aggarwal. Fashion product images dataset. Kaggle, 2019.
<https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset>.

S. Bai et al. Qwen2.5-VL technical report. arXiv:2502.13923, 2025.

A. Bose et al. LoRe: Personalizing LLMs via low-rank reward modeling.
2025. <span style="color: red">\[verify venue/arXiv id\]</span>

R. A. Bradley and M. E. Terry. Rank analysis of incomplete block
designs: I. The method of paired comparisons. *Biometrika*,
39(3/4):324–345, 1952.

W. Chen et al. POG: Personalized outfit generation for fashion
recommendation at Alibaba iFashion. In *KDD*, 2019.

C. Chen et al. TOPIQ: A top-down approach from semantics to distortions
for image quality assessment. *IEEE TIP*, 2024.

P. J. Chia et al. Contrastive language and vision learning of general
fashion concepts. *Scientific Reports*, 12, 2022.

U. Gaur and K. Mikolajczyk. Aesthetics based on fashion images. In
*ICPR*, 2014.

W. Gong and L. Khalid. Aesthetics, personalization and recommendation: A
survey on deep learning in fashion. arXiv:2101.08301, 2021.

X. Han, Z. Wu, Y.-G. Jiang, and L. S. Davis. Learning fashion
compatibility with bidirectional LSTMs. In *ACM Multimedia*, 2017.

D. Hasler and S. Süsstrunk. Measuring colourfulness in natural images.
In *SPIE Human Vision and Electronic Imaging*, 2003.

Y. Hirakawa, T. Wada, K. Morishita, R. Shimizu, T. Furusawa, S. H. Kham,
and Y. Saito. An empirical analysis of GPT-4V’s performance on fashion
aesthetic evaluation. In *SIGGRAPH Asia Technical Communications*, 2024.
arXiv:2410.23730.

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

Marqo. Marqo-FashionSigLIP. Model release, 2024.
<https://huggingface.co/Marqo/marqo-fashionSigLIP>.

N. Murray, L. Marchesotti, and F. Perronnin. AVA: A large-scale database
for aesthetic visual analysis. In *CVPR*, 2012.

C. Nadeau and Y. Bengio. Inference for the generalization error.
*Machine Learning*, 52(3):239–281, 2003.

M. Oquab et al. DINOv2: Learning robust visual features without
supervision. *TMLR*, 2024.

J. Ren, X. Shen, Z. Lin, R. Mech, and D. J. Foran. Personalized image
aesthetics. In *ICCV*, 2017.

C. Schuhmann et al. LAION-5B: An open large-scale dataset for training
next generation image-text models. In *NeurIPS Datasets and Benchmarks*,
2022.

M. Shi, S. Belongie, and C. Cardie. Fashionpedia-Taste: A dataset
towards explaining human fashion taste. arXiv:2305.02307, 2023.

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
