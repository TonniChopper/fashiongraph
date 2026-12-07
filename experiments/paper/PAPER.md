---
abstract: |
  A stylist’s sense of style combines several abilities: knowing the
  vocabulary, knowing what generally works, reading the occasion, seeing
  what suits a body, and learning a client’s own taste. We audit how
  much of each a frozen fashion encoder already has, using linear
  read-outs and existing data only. We first repair the protocol of
  Surrey, the public dataset of per-annotator pairwise fashion votes,
  whose image-level splits leak body-shape copies of the same
  photograph. We then report transfer in one unit for all targets: how
  many of the target’s own votes a ready-made model is worth. The
  encoder knows the vocabulary and reads the occasion from the image. On
  the same held-out pairs, a consensus head reaches 0.636 against a
  human ceiling of 0.673. Photo-aesthetics models are at chance. This
  general preference transfers between a studio panel and a street crowd
  in both directions, not through photographic features: a head trained
  only on street posts is worth about 45 \[31, 63\] of a Surrey
  annotator’s votes. It does not predict which new products sell. The
  particular parts are missing. What suits a body is an interaction that
  additive models miss. A client’s taste must be asked for: on runway
  pairs from one rater (the author), ready-made heads are worth fewer
  than five of the rater’s votes, while 80 of them reach 0.70; on a
  five-person family panel, about 50 mixed votes per person did not beat
  chance. A machine stylist therefore needs a consultation, as a human
  one does.
author:
- |
  Andrii Kozlov  
  Independent researcher  
  `andrey.kozlov.bb2003@gmail.com`
title: |
  The Frozen Eye: Auditing a Fashion Encoder’s Sense of Style,  
  Component by Component
---

# Introduction

Ask a stylist whether an outfit is good and you rarely get a number. You
get *great jacket, wrong shoes*, *right for a wedding, not for the
office*, or *not for your figure*. Taste, as practised, is a bundle of
abilities, not a score. Machine approaches nevertheless tend to reduce
it to one number, either regressed from averaged ratings  or requested
from a vision–language model (VLM) .

We take the opposite route and *audit* a single frozen fashion encoder
against five components of a sense of style:

C1 Vocabulary.  
Does it recognise the garments, details and styling moves a stylist
talks about?

C2 Shared preference.  
Does it know what people generally prefer, beyond photographic quality,
and does that knowledge travel between populations?

C3 Occasion.  
Can it tell what a look is for?

C4 Body.  
Does it see what suits a body, and not only which bodies people prefer?

C5 Person.  
Can it learn an individual’s taste, and from how much data?

All models are linear read-outs of frozen features, fitted in minutes on
a CPU, and all data are public or were collected by the author with four
family volunteers. The audit rests on three ingredients:

- a leakage-free protocol for Surrey , the public dataset of
  per-annotator pairwise fashion votes
  (Section <a href="#sec:protocol" data-reference-type="ref"
  data-reference="sec:protocol">3</a>);

- a unit that makes models for different targets comparable: how many of
  a target’s own votes a ready-made model is worth;

- a scorecard that states, for each component, what the evidence
  supports and how strong it is
  (Table <a href="#tab:scorecard" data-reference-type="ref"
  data-reference="tab:scorecard">4</a>).

Our single message is that a frozen fashion encoder already has the
*general* part of a sense of style (C1–C3). The *particular* parts, this
body and this person (C4, C5), have to be modelled explicitly or asked
for.

#### Contributions.

1.  **A corrected protocol for Surrey.** Its 1,064 images are 266 studio
    photographs, each digitally altered into four body shapes, and
    image-level splits leak these copies. We give a
    base-photograph-disjoint protocol, a ceiling measured on the same
    test pairs, and a quantified audit of the inflation.

2.  **Transfer in the target’s own votes.** Following the
    effective-data-transferred view of Hernandez et al. , we report how
    many of a new user’s or population’s votes a ready-made model is
    worth. This is a reporting unit that makes very different targets
    comparable, not a new estimator.

3.  **A component-wise audit** of a frozen fashion encoder, with three
    findings that go beyond in-domain accuracy:

    - shared preference transfers between a studio panel and a street
      crowd;

    - what suits a body is an interaction that additive taste models
      miss;

    - a client’s own taste must be elicited, which is pilot evidence for
      a “consultation-first” machine stylist.

# Related work

#### Datasets of fashion preference.

Surrey  provides per-annotator pairwise votes on studio images.
Fashion144k  links Chictopia posts to crowd votes and shows that
follower counts dominate them. Hirakawa et al.  collect pairwise
judgments of how well outfits suit three wearers and use them to
evaluate GPT-4V. Fashionpedia-Taste  asks subjects why they like a
fashion image. AesRec  attaches VLM-generated aesthetic scores to
outfits. Compatibility datasets such as Polyvore  and POG  model which
items go together, not which look a person prefers. Of these, Surrey is
the only one we could obtain that combines fashion images with
per-annotator pairwise votes.

#### Image aesthetics.

AVA  and AADB  define aesthetics per image. NIMA , MUSIQ , TOPIQ  and
the LAION aesthetic predictor  predict it from the photograph. We use
them as a photograph-only baseline. A survey of aesthetics and
personalisation in fashion is given in .

#### Personalisation.

FLICKR-AES  and PARA  model a shared preference plus a personal offset.
Priors from other raters have been placed on read-outs of frozen VLM
judges , and low-rank reward models personalise language models . Our
person component borrows this structure. The vote-equivalent value turns
the usual few-shot curve into a statement about what a pretrained model
is worth to a new user.

#### Models as judges.

LLM judges show strong position bias . Multimodal models have been
compared with human aesthetic sensitivity  and fashion judgments .

#### Frozen features.

Fine-tuning can distort pretrained features when labels are scarce .
Fashion encoders such as FashionCLIP  and Marqo-FashionSigLIP  are
strong at retrieval; we ask what they encode about style.

# Data, protocol and the vote-equivalent value

#### Data.

Table <a href="#tab:data" data-reference-type="ref"
data-reference="tab:data">1</a> lists every source.

<div id="tab:data">

| Source             | Content                                                                                                        | Used for                 |
|:-------------------|:---------------------------------------------------------------------------------------------------------------|:-------------------------|
| Surrey             | 1,064 studio images (266 photographs $\times$ 4 bodies), ${\sim}$<!-- -->70k pairwise votes, 10 annotators     | C2, C4, C5 (in domain)   |
| Fashion144k        | 48,050 Chictopia street posts with crowd votes and follower counts                                             | C2 (a second population) |
| Fashionpedia       | 46,781 images with garment and attribute labels                                                                | C1                       |
| Product catalogue  | catalogue images with usage and season tags                                                                    | C3                       |
| Runway pilot       | 2,221 looks from 44 shows; 396 votes from one rater (the author), within-show pairs                            | C3, C5                   |
| Team panel         | 332 votes from five volunteers (the author and four family members) on runway , Fashionpedia and street  pairs | C2, C5                   |
| Visuelle 2.0       | first-12-week sales of 5,354 new fashion products with images                                                  | C2 (a market)            |

Data used in the audit. All taste models read the same frozen 768-d
Marqo-FashionSigLIP embeddings.

</div>

#### Encoder and heads.

Marqo-FashionSigLIP  is kept frozen. Every taste model is a
Bradley–Terry utility  $u(x)=w^\top\phi(x)$ with
$P(A\succ B)=\sigma(u(A)-u(B))$. It is fitted by Newton’s method to
convergence with a small ridge penalty, after a PCA fitted on training
images.

#### Protocol on Surrey.

Every image’s nearest neighbour is one of its own body-shape siblings
(median cosine 0.989). We therefore hold out 20% of base photographs
together with all their siblings, repeat over ten random splits, and
compare methods with the corrected resampled $t$-test ; the overlapping
splits otherwise understate uncertainty.
Appendix <a href="#app:audit" data-reference-type="ref"
data-reference="app:audit">11</a> shows that image-level splits inflate
every embedding-based result by 3–5 points.

#### The human ceiling, on the same pairs.

A model that does not know who is voting cannot be expected to beat the
rest of the panel. On the 1,400 pairs judged by all ten annotators, nine
annotators predict the tenth at 0.673 on the held-out pairs of our
splits (0.676 on all 1,400). We compare models with this ceiling on
exactly the same test pairs. The commonly quoted mean majority share
(0.732) is not an accuracy: ten coin flips score 0.623 on it.

#### The vote-equivalent value.

For a target $t$ (a person, a panel or a crowd), we fit a head *from
scratch* on $k$ of the target’s own votes and score it on the target’s
held-out votes. This gives a learning curve $a_t(k)$. A ready-made model
$s$ with held-out accuracy $a_t(s)$ is worth
$$\mathrm{VEV}_t(s)=\min\{k : a_t(k)\ge a_t(s)\},$$ interpolated on a
log scale between measured $k$. This is the effective-data-transferred
idea of Hernandez et al.  expressed in a user’s judgments. It answers a
practical question: how many judgments would we have to ask this user
for to do as well as the model we already have? A model at or below
chance is worth zero votes. VEV depends on the from-scratch learner and
on interpolation between measured $k$, so we report it with bootstrap
intervals where the number of targets allows, and read it as an order of
magnitude.

# C1 Vocabulary

A stylist needs words for what they see. On Fashionpedia (80/20 split)
we trained linear probes on PCA-256 of the frozen embedding. The probes
cover 24 stylist techniques (unions of Fashionpedia labels,
e.g. layering or a statement piece) and 260 garment details. They reach
mean AUROC 0.902 and 0.925, and every probe except one exceeds 0.80.
From the text tower alone, i.e. zero-shot, the same concepts are
recognised at 0.814 and 0.843. The gap is largest for fit and waistline,
which text describes poorly ($tight$: 0.51 zero-shot vs. 0.86 with a
probe). On Surrey, fit and cut are linearly decodable from the frozen
embedding: fitted vs. loose top 0.938, bottom cut 0.801, skirt
vs. trousers 1.00. Average precision is lower for rare details
(e.g. pleats, 5% prevalence), so the detectors are hints, not labels.

# C2 Shared preference

#### In domain.

On Surrey’s held-out base photographs, a linear head on the frozen
embedding predicts individual votes at $0.645\pm0.024$
(Table <a href="#tab:ladder" data-reference-type="ref"
data-reference="tab:ladder">2</a>,
Figure <a href="#fig:ladder" data-reference-type="ref"
data-reference="fig:ladder">1</a>). The baselines are:

- ten hand-crafted photo features (brightness, contrast, colourfulness ,
  sharpness, framing): 0.551;

- the same plus the scores of four photo-aesthetics models: 0.580;

- the dataset’s own garment and body labels: 0.599.

On the same ten-annotator test pairs, the head scores 0.636 against the
ceiling of 0.673 (difference $-0.036$, 95% CI \[$-0.083$, $+0.011$\]).
Trained without the annotator being predicted, it scores 0.622,
significantly below the ceiling ($-0.051$ \[$-0.094$, $-0.008$\]).
Non-linear read-outs did not help. Random-Fourier-feature kernel heads
(1,024 features, three bandwidths, two penalties) and two-layer MLP
heads (32 or 128 hidden units, Adam, early stopping on held-out training
photographs) were 0.01–0.03 below the linear head. With about 850
distinct training images per split, they overfit.

#### Is it the fashion encoder, or any strong backbone?

We repeated the in-domain parts of the audit with three general encoders
(Appendix <a href="#app:zoo" data-reference-type="ref"
data-reference="app:zoo">12</a>,
Table <a href="#tab:encoders" data-reference-type="ref"
data-reference="tab:encoders">5</a>). Most in-domain findings are
properties of strong frozen backbones in general, not of fashion tuning:

- the shared-preference head ranks the same way;

- body shape is decodable from the body code (0.77–0.86) but not from
  the full embedding (0.35–0.42);

- a basis from nine annotators recovers 43–54% of a new annotator’s
  personal gain.

Fashion tuning adds 2–3 points of shared preference (0.646
vs. 0.615–0.624). It is also the only encoder for which the body
$\times$ outfit term is significant (corrected $t=2.1$; 0.1–0.5 for the
others). The zero-shot parts of C1 and C3 need a text tower, which
DINOv2 lacks; we did not test the general image–text encoders on them.

<div id="tab:ladder">

| Model                                                                            |           votes |  $\rho$ ranking |
|:---------------------------------------------------------------------------------|----------------:|----------------:|
| photo confounds (10)                                                             | $0.551\pm0.027$ |           0.269 |
| photo confounds + four aesthetics scores                                         | $0.580\pm0.020$ |               — |
| body + top + bottom labels (15)                                                  | $0.599\pm0.015$ |           0.471 |
| confounds + labels                                                               | $0.617\pm0.014$ |           0.540 |
| frozen FashionSigLIP, linear head                                                | $0.645\pm0.024$ |           0.625 |
| outfit/body factorisation (Section <a href="#sec:body" data-reference-type="ref" 
 data-reference="sec:body">7</a>)                                                  | $0.654\pm0.022$ |           0.711 |
| nine annotators predict the tenth (1,400 pairs)                                  |           0.676 | 0.728 (5 vs. 5) |

Predicting held-out votes on Surrey (base-photograph-disjoint, 10
splits). $\rho$: Spearman correlation with the panel’s ranking of unseen
looks.

</div>

<figure id="fig:ladder">
![](figures/fig1_ladder.png)
<figcaption>C2 in domain: accuracy on held-out individual Surrey votes
(mean <span class="math inline">±</span> s.d. over 10
base-photograph-disjoint splits). Dashed line: nine annotators
predicting the tenth.</figcaption>
</figure>

#### It is not photographic quality.

On their own, the four photo-aesthetics scores (NIMA , MUSIQ , TOPIQ ,
LAION ) predict votes at 0.505–0.520, and their features add nothing
when fused with FashionSigLIP
(Appendix <a href="#app:zoo" data-reference-type="ref"
data-reference="app:zoo">12</a>). On uniform studio photographs this is
expected, so it shows that Surrey votes are not about the photograph. It
does not show that these models lack fashion knowledge.

Asked which of two looks is more fashionable, a 7B VLM (Qwen2.5-VL )
answered “the right one” in 99.8% of 800 calls; its order-averaged
log-probabilities predict votes at 0.586. A frontier model behaves
differently (Section <a href="#sec:person" data-reference-type="ref"
data-reference="sec:person">8</a>).

#### It travels between populations.

The Chictopia crowd judges street photographs, and its votes are
dominated by follower counts . We remove that confound by comparing
posts with similar follower counts and a clear gap in the
follower-corrected score. A head trained only on such street pairs has
never seen Surrey, yet it predicts the votes of individual Surrey
annotators at 0.59–0.61 across three seeds (95% bootstrap intervals over
base photographs about $\pm0.02$; 0.56 in a body-projected shared
space). It is not driven by body shape (0.592 on pairs that share a
body). It is also not driven by photographic features. Those features
explain only 12–15% of the street head’s utility, and with them
partialled out it still scores 0.58–0.59. Added as one extra feature to
the photo floor fitted on Surrey, it raises that floor from 0.551 to
0.60–0.61 (corrected $t=3.3$–$4.2$). For comparison, photo features plus
four aesthetics scores, all fitted on Surrey votes, reach 0.580. In
votes, the street head is worth about 45 \[31, 63\] of a new Surrey
annotator’s judgments, and the consensus of the other nine about 90
\[59, 163\] (bootstrap over annotators;
Figure <a href="#fig:vev" data-reference-type="ref"
data-reference="fig:vev">2</a>, left).

In the other direction, the Surrey head predicts the street crowd on
follower-matched pairs at 0.535–0.541 (about 15,000 test judgments). A
street head trained from scratch needs more than 320 street pairs to
match that. The two heads are not the same direction (cosine 0.12; rank
correlation of their utilities 0.14–0.22), so we do not claim a single
“taste axis”. What we claim is that each population’s preference
contains information that predicts the other’s.

#### Its limits on new judgments.

On two small sets of new judgments, the Surrey head does not keep its
in-domain accuracy. On the runway pilot it scores 0.474 \[0.41, 0.53\].
On the team panel (five volunteers: the author and four family members)
it scores 0.461 \[0.39, 0.53\]; the panel’s own person-to-person
agreement is 0.572. The panel is small: with 271 votes only accuracies
above about 0.60 are distinguishable from chance. We therefore test a
sharper prediction on the subset where people agree. On Fashionpedia
pairs (agreement 0.75), proportional transfer predicts 0.71 for the
Surrey head, and the observed 0.455 is significantly below it
(difference \[$-0.43$, $-0.07$\], bootstrap over pairs, propagating the
uncertainty of the agreement). A head trained jointly on Surrey and
street pairs is not distinguishable from chance or from proportional
transfer anywhere (panel 0.557 \[0.49, 0.63\]).
Figure <a href="#fig:transfer" data-reference-type="ref"
data-reference="fig:transfer">3</a> summarises.

#### It is not what sells.

A market is a third population. For 5,354 new products in Visuelle 2.0 
we summed sales over the first 12 weeks and all stores. We then took the
residual of their logarithm after season, category, colour and fabric,
so that recognising a best-selling category does not count. No taste
head predicts it: the Surrey, joint and street heads give Spearman
$\rho=-0.01$, $0.05$ and $0.03$, all inside the range of random
directions ($|\rho|\le0.06$ at the 95th percentile). On 5,531 pairs of
products from the same season and category, they score 0.50–0.52. The
images do carry sales information: a ridge on the same embedding, fitted
on sales with five-fold cross-validation, reaches $\rho=0.25$ and 0.61
on the pairs. What people prefer in a pairwise comparison and what a
store sells are different targets, and the frozen eye’s preference
read-out is about the former.

# C3 Occasion

#### From the image.

We built 4,200 counterbalanced quadruples (two catalogue images, two
usage or season phrases) over seven boundaries . Each phrase appears
equally often on both sides, so an image-blind text prior scores exactly
0.5. Following Winoground , zero-shot FashionSigLIP reaches a pair score
of 0.847 and a group score of 0.465 (chance 0.167). Occasion is read
better than temperature (formal vs. athletic 0.936; cold vs. mild
0.728). Choosing the context for a garment (0.712) is easier than
choosing the garment for a context (0.532). An earlier version of this
benchmark, in which a text-only prior scored 0.76–1.00, is discarded.

#### In a person’s choices.

In the runway pilot, 90 pairs were asked under two different occasions.
The rater’s choice changed in 46% \[34, 59\] of the 56 pairs with two
decisive answers, while 20 swapped repeats never changed; the rater may
have remembered repeats, so this control is weak. A zero-shot occasion
score, the cosine between a look and the occasion phrase, predicts
occasion-conditioned votes at 0.623 \[0.54, 0.70\]. A personal head
without the occasion predicts them at 0.594, and adding the occasion
score gives 0.645. All of this comes from one rater.

# C4 Body

Surrey shows the same outfit on four bodies, which allows a
counterfactual analysis.

#### Main effect: which bodies are preferred.

We call the mean of a photograph’s four sibling embeddings its *outfit
code* and an image’s deviation from that mean its *body code*. Body
shape is decoded from the body code at 0.831, against 0.362 from the
full embedding at equal dimensionality (four classes, chance 0.25). The
body-shape label alone predicts 0.585 of votes, with Bradley–Terry
utilities apple $-0.49$, pear $-0.02$, hourglass $+0.25$, column
$+0.26$. Because the bodies are digital alterations, this may partly
reflect editing artefacts. Either way, a taste model trained on these
votes learns to rank people’s bodies, which a stylist must not do.
Projecting out the top 32 body-code directions removes it: body shape is
then no longer linearly decodable (0.24), and accuracy on pairs that
share a body is unchanged (0.616 vs. 0.616).

#### Interaction: what suits which body.

A stylist’s question is different: is outfit A better than outfit B *on
this body*? We estimated the ranking of the 30 top–bottom combinations
separately for each body shape and correlated the rankings across
bodies, correcting for their split-half reliability (0.95–0.97). Column,
hourglass and pear rank outfits almost identically (disattenuated
$r=0.94$–$0.98$). Apple ranks them differently ($r=0.71$–$0.74$); a
combination moves by 6.5 of 30 places across bodies at the median.
Adding body $\times$ garment terms to the label model raises accuracy on
apple same-body pairs from 0.516 to 0.564 ($p\approx0.07$, corrected).
On the embedding, an apple-specific outfit term raises it from 0.612 to
0.631. The body code already carries part of this interaction, because
it encodes how a particular garment sits on the altered figure.
Two-layer MLP heads on the embedding, with or without the body label, do
not recover more of it: on apple same-body pairs they score 0.58–0.61,
against 0.60–0.62 for the linear head on the same inputs. With about 850
training images, we cannot tell whether the encoder holds more of the
interaction in a form that a larger non-linear model could read.

So a stylist model should be *body-aware but not body-judging*: compare
outfits for a given body, never bodies with each other. The interaction
is concentrated in one of four digitally altered female silhouettes, and
we do not know how it generalises to real bodies.

# C5 Person

#### People differ, along few directions, but not ones a model can guess.

On Surrey, someone else’s head predicts a person at 0.594, the consensus
at 0.653, and the person’s own head at 0.711. We model person $p$ as
$u(x\mid p)=\phi(x)^\top(w_0+Uz_p)$: a consensus $w_0$ plus $r$
directions of individual departure $U$. Each person then has $r+1$
numbers, a weight on the consensus and $r$ coordinates. If $U$ is
estimated with the person’s training votes included, four numbers
recover 91% of the personal gain. If it is estimated only from the other
nine, they recover 50%
(Table <a href="#tab:field" data-reference-type="ref"
data-reference="tab:field">3</a>). Ten annotators differ along a few
directions, but a new person’s direction is only half predictable from
the others. We name directions by their most correlated concepts from a
vocabulary of 1,295 fashion terms. The vocabulary was compiled from a
fashion knowledge graph we built for a stylist prototype and is noisy.
The two main directions, confirmed by labels the naming never saw, are
skirts vs. trousers ($R^2=0.59$) and fitted vs. loose ($R^2=0.66$).

<div id="tab:field">

|                         |                           |       |                           |       |
|:------------------------|--------------------------:|------:|--------------------------:|------:|
|                         | basis includes the person |       | basis from the other nine |       |
| Model                   |                     votes | share |                     votes | share |
| consensus               |                     0.653 |   24% |                     0.635 |    0% |
| rank 1 (2 numbers)      |                     0.676 |   54% |                     0.641 |    8% |
| rank 3 (4 numbers)      |                     0.704 |   91% |                     0.673 |   50% |
| own model (160 weights) |                     0.711 |  100% |                     0.711 |  100% |

C5 on Surrey: personal models on held-out votes (10 splits). Share of
gain is relative to the gap from the consensus trained without the
person (0.635) to the person’s own model (0.711).

</div>

#### What a ready-made model is worth to a new person.

Figure <a href="#fig:vev" data-reference-type="ref"
data-reference="fig:vev">2</a> shows learning curves from a person’s own
votes, with ready-made models as horizontal lines.

- *In domain* (a new Surrey annotator), the consensus of the other nine
  is worth about 90 \[59, 163\] of the person’s votes, and the
  street-crowd head about 45 \[31, 63\].

- *On new material* (the runway pilot, within-show pairs, house held
  out), the Surrey head is worth nothing (0.488). The joint head is
  worth about 5 votes (0.569), and a head trained on a frontier model’s
  votes about 3 (0.537). From scratch, the rater’s own votes reach 0.59
  after 10, 0.66 after 40, and 0.70 after 80 (0.715 \[0.63, 0.79\] with
  all votes, leaving out one house at a time).

This is what a human stylist’s consultation does: on familiar ground
general knowledge carries far, and on new ground the client has to be
asked. It is shown on one rater, the author. On the team panel, a
person’s own head does not beat chance (0.53). Each person cast about 54
decisive votes, mixed across runway, catalogue and street sources, of
which about 43 were used for training in each fold. The minimum
consultation therefore depends on the domain, and possibly on the
person.

<figure id="fig:vev">
![](figures/fig9_vote_value.png)
<figcaption>Vote-equivalent value. Black: accuracy of a head trained
only on <span class="math inline"><em>k</em></span> of the target’s own
votes (held-out votes; left: Surrey annotators,
base-photograph-disjoint; right: the runway rater, one house held out at
a time). Dashed: ready-made models with no adaptation. Where a dashed
line crosses the curve is the number of own votes the model is
worth.</figcaption>
</figure>

#### A frontier model as a rater.

Three independent instances of Claude Opus 5.5 (Anthropic, November
2026) rated side-by-side composites of the pilot and panel pairs
(protocol in Appendix <a href="#app:prompt" data-reference-type="ref"
data-reference="app:prompt">13</a>). Unlike the 7B model, they do not
answer by position: they were consistent on 36 swapped repeats in 100%,
100% and 86% of cases. On panel pairs judged by at least two people,
Claude agrees with a person on 0.598 of comparisons and people with each
other on 0.577. The 90% CI of the difference ($-0.06$, $+0.10$) is
within a $\pm0.10$ margin but not $\pm0.05$. The three instances agree
with each other on 0.85–0.89 of pairs, so they behave like one
consistent rater with its own taste, not like a panel.

<figure id="fig:transfer">
![](figures/fig8_transfer.png)
<figcaption>Ready-made models on new judgments: accuracy on decisive
votes with 95% cluster-bootstrap CIs, on the runway pilot (one rater,
267 votes) and the team panel (five raters, 271 votes). Grey band: panel
agreement between two people (0.572) and a person vs. the rest
(0.633).</figcaption>
</figure>

# Scorecard and discussion

<div id="tab:scorecard">

| Component            | Finding                                                                                                                                                                                                                  | Evidence                                                                                |
|:---------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------|
| C1 Vocabulary        | Recognises garment details and techniques (AUROC 0.90–0.93); fit is weak zero-shot, strong with a probe                                                                                                                  | strong (46k labelled images)                                                            |
| C2 Shared preference | Near the human ceiling in domain; not photographic quality; transfers between studio panel and street crowd, not via photo features (VEV $\approx$<!-- -->45 votes; $>$<!-- -->320 street pairs); does not predict sales | strong in domain and across these two populations; weak on new raters                   |
| C3 Occasion          | Read from the image (0.85); changes a person’s choice in about half of the pairs                                                                                                                                         | strong for recognition; one rater for preference                                        |
| C4 Body              | Votes rank bodies (removable); what suits a body is an interaction, concentrated in one shape                                                                                                                            | moderate (one dataset, digital bodies)                                                  |
| C5 Person            | People differ along few directions, but a new person must be asked; 80 own votes reach 0.70                                                                                                                              | pilot (one rater; not replicated on 5 raters with $\approx$<!-- -->54 mixed votes each) |

Scorecard: how much of a sense of style a frozen fashion encoder has,
and how strong the evidence is.

</div>

#### What the audit supports.

Table <a href="#tab:scorecard" data-reference-type="ref"
data-reference="tab:scorecard">4</a> summarises. A frozen fashion
encoder already has most of a stylist’s “eye”: vocabulary, a sense of
what generally works, and occasion. That general sense is not an
artefact of one dataset, since it carries between a studio panel and a
street crowd. Two things are missing, and they are the ones a human
stylist also cannot know in advance: what suits this particular body,
and what this particular person likes. The first is an interaction that
an additive taste model averages away. The second must be elicited. This
argues for a different design of a machine stylist: a frozen eye plus a
short consultation and a body-conditioned comparison, not a single taste
score.

#### What it does not support.

It does not support a claim that any consensus taste model is useful for
any person. On our small sets of new judgments, ready-made heads were
worth little, and the sets cannot detect weak effects. Nor does it
support a single shared “taste axis”: the studio and street heads
predict each other while pointing in different directions.

#### Limitations.

- *Surrey* is small and old (ten annotators, 266 photographs, 2014), and
  its bodies are digital alterations.

- *The person component* rests on one rater (the author) for the
  positive result. The team panel is small (five raters, 148 decisive
  pairs), not independent of the author (who is one of the five and
  designed the pairs), and drawn from one family.

- *Model scope.* The audit is built around one fashion encoder. Three
  general encoders reproduce its in-domain structure
  (Table <a href="#tab:encoders" data-reference-type="ref"
  data-reference="tab:encoders">5</a>), but only on Surrey. Heads are
  linear; kernel and small MLP heads did not help, and we do not
  fine-tune or test newer encoders such as SigLIP 2 or DINOv3. “The
  encoder knows” means “it is readable by a small head on frozen
  features”.

- *Vote-equivalent values* come from interpolated learning curves and
  inherit their noise. Values for the pilot have wide uncertainty.

- *Exploratory analyses.* The transfer and person analyses were shaped
  while data were coming in; we report every variant we ran and do not
  correct for multiple comparisons.

#### Future work.

The open component is C5 at scale. The design follows directly from this
paper:

- a crowdsourced panel of several dozen raters with more than 1,000
  votes per domain (runway and street separately), at least 100
  within-domain votes per rater, plus occasion-conditioned repeats;

- vote-equivalent values for every ready-made model, measured per rater;

- body-conditioned comparisons on real bodies rather than digital
  alterations;

- from recognising styling techniques to suggesting them: which
  technique (a half-tuck, layering, a statement piece) would improve
  *this* outfit for *this* person, evaluated by asking people to compare
  an outfit with and without the suggested change.

The collection tool already exists. A second paper will report this
study.

# Conclusion

Audited component by component, a frozen fashion encoder has a large
part of a sense of style. It names what it sees, reads the occasion, and
knows what people generally prefer, well enough that a studio panel and
a street crowd predict each other. It does not know what suits a
particular body without modelling the interaction, and it cannot know a
particular person’s taste without asking. Measuring models in the
target’s own votes makes this concrete. It tells a builder when a
ready-made taste model is enough and when a machine stylist needs a
consultation first.

# Ethics and data

The team panel were the author and four family members who volunteered
and agreed to the anonymised research use of their votes. Votes are
stored under salted hashes; no images, names or other personal data of
raters were collected. Surrey is available from its authors;
Fashionpedia is CC BY 4.0; Fashion144k is for non-commercial research;
RichWear is obtained under an authorisation agreement; runway images are
used for research only and not redistributed. Taste models trained on
human votes can learn to rank bodies
(Section <a href="#sec:body" data-reference-type="ref"
data-reference="sec:body">7</a>). A deployed system should compare
outfits for a given body and never present itself as a judge of people.

# Reproducibility

Every number comes from a script in the released repository
(<https://github.com/TonniChopper/fashiongraph/tree/frozen-eye-v1/experiments>),
with results stored as JSON:

- protocol and in-domain results: `taste_v2.py`, `audit_checks.py`,
  `review_checks.py`, `review_checks2.py`;

- vote-equivalent values and cross-population transfer: `vote_value.py`,
  `review_checks3.py`;

- encoder robustness and MLP heads: `review_checks4.py`;

- body interaction: `body_interaction.py`;

- vocabulary: `styling_eval.py`;

- sales: `visuelle_sales.py`;

- occasion: `context_v2.py`, `runway_eval.py`;

- street data: `street_fashionability.py`, `street_taste_head.py`;

- panel: `team_eval.py`;

- figures: `make_figures.py`.

Except for computing embeddings, everything runs on a CPU with NumPy in
minutes. A step-by-step guide is in `experiments/README.md`.

# Acknowledgments

We thank the family members who volunteered their judgments for the team
panel. This work was done independently, without institutional support
or funding, on a personal laptop.

#### Use of AI assistants.

AI assistants (Claude, Anthropic) were used throughout this project as
tools: to speed up writing analysis code, to brainstorm experimental
designs, to search and summarise related literature, and to edit the
manuscript for structure, formal style and grammar. Separately, and only
as a studied object, the model also served as a rater
(Section <a href="#sec:person" data-reference-type="ref"
data-reference="sec:person">8</a>); those votes were never used as
training labels. All experiments were run, and all reported numbers
produced, by the released scripts; the author checked the code and the
results and takes full responsibility for the content.

# Protocol audit

|                                | image-level split | base-photo split |
|:-------------------------------|------------------:|-----------------:|
| photo confounds (10 features)  |             0.575 |            0.543 |
| frozen head, PCA-256           |             0.682 |            0.642 |
| consensus model, per annotator |             0.676 |            0.635 |
| own per-annotator model        |             0.754 |            0.702 |
|                                |  gradient descent |        converged |
| frozen head, full 768-d        |             0.603 |            0.695 |

Accuracy on held-out individual Surrey votes under image-level
vs. base-photograph-disjoint splits, and gradient descent (500 steps)
vs. converged Newton (full 768-d, image-level split).

Four consensus figures appear in the paper. They differ in setting, not
in model:

- 0.645: PCA-256, pooled votes;

- 0.653: factorised 160-d features, trained on all ten annotators,
  accuracy averaged per annotator;

- 0.635: the same, but trained without the person being predicted;

- 0.601–0.609: the body-blind head in a shared space.

The pilot rater’s 27% ties are excluded from all accuracies.

# Other encoders

| Encoder                       | trained for        |  head | fused gain | own score |
|:------------------------------|:-------------------|------:|-----------:|----------:|
| FashionSigLIP                 | fashion image–text | 0.645 |          — |         — |
| DINOv2 ViT-B/14               | self-supervised    | 0.630 |   $+0.002$ |         — |
| OpenCLIP ViT-B/16             | general image–text | 0.622 |   $+0.003$ |         — |
| SigLIP ViT-B/16               | general image–text | 0.621 |   $+0.005$ |         — |
| NIMA                          | photo aesthetics   | 0.595 |   $-0.005$ |     0.505 |
| MUSIQ                         | photo aesthetics   | 0.571 |   $+0.005$ |     0.520 |
| LAION aesthetic               | photo aesthetics   | 0.556 |    $0.000$ |     0.507 |
| TOPIQ-IAA                     | photo aesthetics   | 0.541 |   $-0.016$ |     0.515 |
| Qwen2.5-VL-7B, rating distr.  | VLM                | 0.581 |   $+0.003$ |     0.571 |

Frozen encoders as taste features on Surrey: linear head on held-out
votes, paired gain when fused with FashionSigLIP, and the encoder’s own
aesthetic score as a single feature.

<div id="tab:encoders">

|                   |       |           |           |           |           |       |
|:------------------|------:|----------:|----------:|----------:|----------:|------:|
|                   |    C2 |   C4 body |           |           | C5 person |       |
| Encoder           |  head | body code | full emb. | apple $t$ |       own | share |
| FashionSigLIP     | 0.646 |     0.831 |     0.362 |      2.12 |     0.705 |   54% |
| DINOv2 ViT-B/14   | 0.624 |     0.863 |     0.423 |      0.50 |     0.690 |   49% |
| OpenCLIP ViT-B/16 | 0.615 |     0.818 |     0.354 |      0.16 |     0.689 |   43% |
| SigLIP ViT-B/16   | 0.617 |     0.770 |     0.346 |      0.09 |     0.688 |   49% |

The in-domain audit repeated with other frozen encoders (Surrey, 5
base-photograph-disjoint splits). C5 share: the part of the gap from
consensus to own model that a rank-3 basis from the other nine
annotators recovers.

</div>

# Protocol for model raters

Each instance ran as a separate agent session and saw one pair at a time
as a single composite image (left look, right look), with the occasion
phrase when the pair had one. The answers were the same as the human
raters’: left, right, can’t choose, or both are bad. Each instance also
named the decisive factor from the same fixed list that human raters
used (overall impression, combination, occasion, silhouette, colour,
details, texture, accessories, hair). Instances did not see each other’s
or anyone’s votes. Swapped repeats were interleaved with other pairs.
Model votes were stored separately and never used to fit the heads
reported here.

<div class="thebibliography">

99

P. Aggarwal. Fashion product images dataset. Kaggle, 2019.
<https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset>.

S. Bai et al. Qwen2.5-VL technical report. arXiv:2502.13923, 2025.

A. Bose et al. LoRe: Personalizing LLMs via low-rank reward modeling.
2025.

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

D. Hernandez, J. Kaplan, T. Henighan, and S. McCandlish. Scaling laws
for transfer. arXiv:2102.01293, 2021.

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

G. Skenderi, C. Joppi, M. Denitto, B. Scarpa, and M. Cristani. The
multi-modal universe of fast-fashion: the Visuelle 2.0 benchmark. In
*CVPR Workshops*, pages 2240–2245, 2022.

H. Talebi and P. Milanfar. NIMA: Neural image assessment. *IEEE TIP*,
27(8), 2018.

T. Thrush et al. Winoground: Probing vision and language models for
visio-linguistic compositionality. In *CVPR*, 2022.

T. Assi. Vogue runway top-15 houses, 512px. Hugging Face dataset
`tonyassi/vogue-runway-top15-512px`.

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
