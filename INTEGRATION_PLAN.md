# Integration Plan — Fashion-RAG + Khalid & Gong survey → FashionGraph

Two papers the user flagged, read in full, turned into concrete project work. Three parts:
**(A)** Fashion-RAG → the generative head; **(B)** the survey's datasets → the download
script + how we use each; **(C)** a practical plan to improve the *actual application*
(product/engineering, not research).

---

## A. Fashion-RAG → the generative head (`fg/generate/`)

**Paper:** Sanguigni, Morelli, Cornia, Cucchiara, *Fashion-RAG* (arXiv:2504.14011, 2025).
**Mechanism (verified from the PDF):** a text spec is used as a query to **retrieve the
top-Nr garments** by CLIP cosine similarity; each retrieved garment image is encoded and
**textual-inversion** projects it into the Stable Diffusion CLIP **text-embedding space** as
**Nv = 16 pseudo-tokens**; those tokens are concatenated with the user prompt and a **frozen**
SD U-Net generates the look, carrying fine-grained attributes from the retrieved garments.
Trained/evaluated on **Dress Code**. Metrics: LPIPS↓, SSIM↑ (paired), FID↓, KID↓ (paired +
unpaired), CLIP-T↑ (prompt fidelity), CLIP-I↑ (fidelity to retrieved garments). Key finding:
more retrieved garments (Nr↑) improves FID/KID (realism) but CLIP-I peaks at Nr = 1 (closest
single match) — a realism-vs-specificity trade-off.

**Why this is the right blueprint for us — we already own ~80% of it:**

| Fashion-RAG stage | Our existing component | Gap to build |
|---|---|---|
| retrieve top-Nr garments (CLIP cosine) | `fg/vision/runway.py` + `fg/vision/index.py` (`VisualIndex`, `FashionRetriever`) over 2,200 runway + product index | none — reuse |
| garment features | frozen **FashionSigLIP** embeddings (cached) | none — reuse |
| textual inversion → SD tokens | — | **new**: a small projection head FashionSigLIP-emb → SDXL text tokens |
| frozen diffusion generate | — | **new**: SDXL (+ ControlNet/IP-Adapter) wrapper, frozen |
| eval | `fg/vision/runway_eval.py` pattern | add FID/KID/CLIP-I harness |

**Our upgrade over the paper:** retrieve **KG-grounded**, not flat-similarity — route the
query through the knowledge graph (designer lineage, fabric, era, aesthetic) so "generate a
look in the Margiela-deconstruction lineage, wool suiting" retrieves the *right* reference
set. This is the KG4MM direction the rest of FashionGraph already commits to, applied to
generation.

**Build plan (`fg/generate/`), frozen-first, placeholders where weights are needed:**
1. `retriever_bridge.py` — wrap `FashionRetriever` to return top-Nr garment embeddings for a
   text (or KG-node) query. *(reuse; ~done)*
2. `textual_inversion.py` — a learned adapter: FashionSigLIP garment embedding → Nv SDXL text
   tokens. Train only this adapter; SDXL frozen (mirrors our "frozen features + linear head"
   philosophy). **Placeholder: SDXL weights + a small train loop on Dress Code / our runway.**
3. `generate.py` — compose user prompt ⊕ pseudo-tokens → frozen SDXL (+ IP-Adapter for a
   reference pose / board layout) → image.
4. `eval.py` — FID/KID (paired+unpaired), CLIP-T, CLIP-I vs retrieved items; sweep Nr∈{1,2,3}.
5. API + canvas: `/generate` endpoint; Atelier buttons **"generate a look from this brief"**
   and **"generate a variant of this card"** → retrieve → invert → generate → drop a new image
   card. Closes the design loop.

**Scope honesty:** generation is the *last* phase and needs GPU + SDXL weights (M4/Colab).
The retrieval + KG grounding (steps 1, and the query side of 5) are reusable today; the only
genuinely new, weight-dependent pieces are the inversion adapter and the SDXL wrapper.

---

## B. Khalid & Gong survey → datasets + how we use them

**Paper:** Khalid & Gong, *Exploring AI in Fashion: Aesthetics, Personalization, Virtual
Try-On, Forecasting* (arXiv:2101.08301; v2 2026, *Multimedia Systems*). A review across our
four exact territories, with per-domain dataset/metric catalogs and the cross-domain
dependencies (aesthetics-informed personalization, trend-informed recommendation) that
justify our persona/context design. All useful datasets are now in
`scripts/download_datasets.py` (`--list` shows source + use). Mapping:

| Dataset | Domain | Roadmap use (which feature) | Priority |
|---|---|---|---|
| **Polyvore Outfits** (Vasileva 2018) | compatibility | FITB + compatibility → `goes_with` KG edges; grounds canvas **compose-outfit** | **P0** |
| **IQON3000** (Song 2019) | compatibility | large outfit-compat + likes → preference/persona signal | P1 |
| **Taobao iFashion / POG** | personalization | user-item-outfit rec at scale → cold-start personas, popularity (AesRec base) | P1 |
| **VISUELLE** (Skenderi 2022) | forecasting | new-product **sales forecasting** → the B2B **"predict / rate a trend"** feature | **P0** |
| **StreetStyle-27K** (Matzen 2017) | forecasting/aesthetics | REAL street photos → the **confound-controlled real-photo benchmark** (taste item 6) + trend | **P0** (research) |
| **Neo-Fashion** (Kim 2022) | forecasting | designer-level trend evolution over seasons | P2 |
| **Dress Code** (Morelli 2022) | try-on/generation | the generative head's training data (Part A) | P1 |
| **VITON-HD** (Choi 2021) | try-on | high-res try-on baseline | P2 |
| **CLOTH3D** (Bertiche 2020) | 3D geometry | garment-on-body geometry → the **silhouette register** FashionSigLIP misses (taste §5) | P1 (research) |
| **TailorNet** (Patel 2020) | 3D geometry | pose/shape-conditioned garment geom → the pose-aware embedding (item 4) | P1 (research) |
| **DeepFashion** (Liu 2016) | vision | attributes + landmarks → parsing/segmentation eval | P2 |

**Cross-domain dependencies the survey names (and we already exploit):** aesthetics-informed
personalization (our personas + context-conditional scoring) and trend-informed
recommendation (KG + VISUELLE forecasting feeding the stylist). Worth one sentence in the
thesis background citing the survey for this framing.

---

## C. Application improvement plan (the actual product, not research)

Concrete engineering/product work to make the shipped app better, independent of the paper.
Prioritised; each item names the component.

### P0 — correctness & the two highest-value features
1. **`goes_with` compatibility capability.** Ingest Polyvore Outfits → `goes_with` KG edges;
   add `fg/capabilities/.../compatibility.py` answering "do these go together?" + Complete-the-
   Look (FITB). Wire into the canvas **group→compose** flow (the group already exists). This is
   the most-requested stylist function and is grounded, not generative.
2. **Trend forecasting capability (B2B).** Wire **VISUELLE** into `TrendAnalyzer` → an actual
   "predict / rate this trend" output (sales trajectory + confidence), the feature the user
   asked about. Backend `/trend/forecast`; a trend card with a trajectory sparkline on the canvas.
3. **Persona-aware, context-conditional stylist.** Replace the look-review's scalar "sense of a
   stronger look" with the frozen-feature, **context-conditional** head (§6) and surface the
   **polarising-look flag** (§7) as a UI badge ("this will divide opinion"). Ask the occasion;
   score appropriateness, not a single beauty number.
4. **Fix `.gitignore` bug.** `frontend/node_modules` and `experiments/paper/PAPER.pdf` are
   merged onto one line (missing newline) → neither is ignored correctly. One-line fix.

### P1 — robustness, onboarding, ops
5. **Taste onboarding.** A short "pick the better look" flow (k≈15–20 pairs) → few-shot persona
   assignment (`persona_fewshot.py` logic) → the stylist personalises from first session
   (cold-start). Store the user's persona mixture in `memory`.
6. **Real-photo caveat in the UI.** The confound floor is clean on controlled data but not real
   photos; when a user uploads a phone photo, down-weight production-value cues and say so.
7. **Agent guardrails.** Bound the ReAct web-search loop (max steps, timeout, domain allow-list
   already partial), cache fetches, and show tool steps — the self-growing ingest should be
   rate-limited and reversible.
8. **Serving polish.** Health/readiness probes, request timeouts, graceful degradation already
   exists — add structured error cards on the canvas instead of "atelier hit an error."
9. **Tests + CI.** The repo has a good test suite; add a GitHub Action running `pytest` + a
   smoke test of `/agent`, `/analyze`, `/compose`. Dockerfile already multi-stage.

### P2 — generative loop, breadth, scale
10. **Generative head (Part A)** behind a feature flag — "generate a look/variant" on the canvas.
11. **Compatibility at scale** via IQON3000 / POG once Polyvore proves the edge type out.
12. **Parsing upgrade** (DeepFashion attributes) for per-item nodes from one outfit photo.
13. **3D geometry probe** (CLOTH3D/TailorNet) feeding a pose-aware embedding — bridges the
    research (silhouette gap) back into a better look-review for fit/silhouette advice.

**Suggested order:** P0.4 (trivial) → P0.1 (`goes_with`, high value, no new models) →
P0.2 (VISUELLE trend) → P0.3 (persona/context stylist) → P1 onboarding/ops → P2 generation.

---

*Sources read in full: arXiv:2504.14011 (Fashion-RAG), arXiv:2101.08301 (Khalid & Gong).
Datasets are catalogued in `scripts/download_datasets.py --list`. Research items reference the
experiments in `experiments/` and the paper in `experiments/paper/`.*
