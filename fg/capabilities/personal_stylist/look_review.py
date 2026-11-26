"""Personal Stylist — Look Review.

Photo in → structured styling review out. Pipeline: segment the outfit into
garments, embed the look with the fashion embedder, retrieve visually similar
catalog pieces, pull styling knowledge from RAG, then have the LLM synthesise a
review (silhouette, palette, occasion-fit, and concrete suggestions).

Every perception component is optional and injected, so the capability degrades
gracefully (and is testable with fakes): no segmenter → skip garments; no index
→ skip visual references; it still writes a useful RAG-grounded review.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from fg.brain.context_builder import ContextBuilder, FusionContext
from fg.brain.output_contract import Depth, Format, OutputContract
from fg.capabilities._prompts import GROUNDING_DISCIPLINE, STYLING_RUBRIC
from fg.capabilities.base import Capability, CapabilityResult
from fg.llm.base import LLM, Message

logger: logging.Logger = logging.getLogger(__name__)


@dataclass
class Perception:
    """What the vision stack understood about a look.

    Attributes:
        garments: Detected garment labels (may be empty).
        similar: Visually similar catalog hits (may be empty).
        aesthetic_score: Body-blind taste percentile 0–100 (``None`` if no taste head).
    """

    garments: list[str] = field(default_factory=list)
    similar: list[dict[str, Any]] = field(default_factory=list)
    aesthetic_score: int | None = None
    movements: list[tuple[str, float]] = field(default_factory=list)
    associations: list[dict[str, Any]] = field(default_factory=list)
    runway_designers: list[tuple[str, float]] = field(default_factory=list)
    runway_collections: list[tuple[str, float]] = field(default_factory=list)
    runway_lineage: list[str] = field(default_factory=list)
    runway_era: dict | None = None
    viewpoints: list[tuple[str, float]] = field(default_factory=list)
    polarisation: dict[str, Any] = field(default_factory=dict)
    context_fit: dict[str, Any] | None = None
    techniques: list[tuple[str, str, float]] = field(default_factory=list)
    details: list[tuple[str, str, float]] = field(default_factory=list)
    moves: list[tuple[str, str, float]] = field(default_factory=list)

    def techniques_text(self) -> str:
        """Renders detected techniques, garment details and (weaker, zero-shot) styling moves."""
        fmt = lambda hits: ", ".join(f"{label} ({p})" for _, label, p in hits)  # noqa: E731
        lines = []
        if self.techniques:
            lines.append(f"techniques: {fmt(self.techniques)}")
        if self.details:
            lines.append(f"garment details: {fmt(self.details)}")
        if self.moves:
            lines.append(f"styling moves (zero-shot, weaker): {fmt(self.moves)}")
        return "; ".join(lines)

    def viewpoints_text(self) -> str:
        """Renders the style viewpoints the look reads as, + polarisation/fit."""
        if not self.viewpoints:
            return ""
        vps = ", ".join(f"{n} ({s})" for n, s in self.viewpoints)
        out = f"Reads as: {vps}"
        if self.polarisation.get("flag"):
            out += f"\nPolarising: {self.polarisation.get('text', '')}"
        if self.context_fit:
            out += f"\nOccasion fit: {self.context_fit.get('text', '')}"
        return out

    def runway_text(self) -> str:
        """Renders nearest runway designers/collections + top-match lineage."""
        if not self.runway_designers:
            return ""
        d = ", ".join(f"{n} ({s})" for n, s in self.runway_designers)
        c = ", ".join(f"{n} ({s})" for n, s in self.runway_collections)
        out = f"Designers: {d}\nCollections: {c}"
        if self.runway_era:
            e = self.runway_era
            out += (f"\nEra (median year of the nearest archive looks of the top house): {e['label']}, "
                    f"range {e['range'][0]}–{e['range'][1]}; closest shows: {', '.join(e['closest_shows'])}")
            if e.get("why"):
                out += ("\nWhy it reads as that house (its photo signature in the KG, seen in this look): "
                        + ", ".join(e["why"]))
        if self.runway_lineage:
            out += "\nLineage of top match (from KG): " + "; ".join(self.runway_lineage[:5])
        return out

    def movements_text(self) -> str:
        """Renders the nearest aesthetic movements."""
        return ", ".join(f"{n} ({s})" for n, s in self.movements) if self.movements else ""

    def associations_text(self) -> str:
        """Renders KG-linked design-language associations + their lineage."""
        lines: list[str] = []
        for a in self.associations:
            lineage = "; ".join(a.get("facts", [])[:4])
            lines.append(f"- {a['entity']} (sim {a['score']}): {lineage}")
        return "\n".join(lines)

    def garments_text(self) -> str:
        """Human-readable garment list."""
        return ", ".join(self.garments) if self.garments else "(not detected)"

    def similar_text(self, limit: int = 5) -> str:
        """Renders similar catalog items as labelled lines."""
        lines: list[str] = []
        for hit in self.similar[:limit]:
            title = hit.get("title") or hit.get("category", "item")
            colour = hit.get("colour", "")
            score = hit.get("score", 0.0)
            lines.append(f"- {title} ({colour}) · sim={score}")
        return "\n".join(lines) if lines else "(no visual references)"


class LookReview(Capability):
    """Reviews an outfit photo and gives styling guidance.

    Attributes:
        name: Capability id.
        intents: Router intents served.
        llm: Language model backend.
        embedder: Optional fashion image/text embedder.
        segmenter: Optional garment segmenter.
        visual_index: Optional visual index for similar-look retrieval.
        context_builder: Supplies RAG styling knowledge.
    """

    name = "look_review"
    intents = ("style",)

    def __init__(
        self,
        llm: LLM,
        *,
        embedder: Any | None = None,
        segmenter: Any | None = None,
        visual_index: Any | None = None,
        aesthetic_scorer: Any | None = None,
        movement_matcher: Any | None = None,
        style_viewpoints: Any | None = None,
        kg_linker: Any | None = None,
        runway_linker: Any | None = None,
        styling_detector: Any | None = None,
        kg: Any | None = None,
        context_builder: ContextBuilder | None = None,
        vision: bool = False,
    ) -> None:
        """Initializes the look-review capability.

        Args:
            llm: LLM backend.
            embedder: Optional ``FashionEmbedder``.
            segmenter: Optional ``GarmentSegmenter``.
            visual_index: Optional ``VisualIndex``.
            aesthetic_scorer: Optional ``TasteHead`` (body-blind learned taste signal).
            movement_matcher: Optional ``MovementMatcher`` (art/architecture lineage).
            context_builder: Optional RAG context builder.
        """
        self.llm = llm
        self.embedder = embedder
        self.segmenter = segmenter
        self.visual_index = visual_index
        self.aesthetic_scorer = aesthetic_scorer
        self.movement_matcher = movement_matcher
        self.style_viewpoints = style_viewpoints
        self.kg_linker = kg_linker
        self.runway_linker = runway_linker
        self.styling_detector = styling_detector
        self.kg = kg
        self.context_builder = context_builder or ContextBuilder(None)
        self.vision = vision

    def run(
        self, request: Any, contract: OutputContract | None = None
    ) -> CapabilityResult:
        """Reviews the look at the given image path.

        Args:
            request: Image path ``str`` or dict ``{"image_path", "occasion"}``.
            contract: Output policy; defaults to detailed report.

        Returns:
            A :class:`CapabilityResult` with the styling review.

        Raises:
            FileNotFoundError: If the image can't be opened.
        """
        image_path, occasion = self._parse_request(request)
        image = self._load_image(image_path)
        return self.review(image, occasion=occasion, contract=contract)

    def review(
        self, image: Any, *, occasion: str = "", contract: OutputContract | None = None
    ) -> CapabilityResult:
        """Reviews an already-loaded image (testable seam).

        Args:
            image: A PIL image (or any object the injected components accept).
            occasion: Optional occasion/context (e.g. "job interview").
            contract: Output policy.

        Returns:
            The styling review result.
        """
        contract = contract or OutputContract(Depth.DETAILED, Format.REPORT)
        perception = self._perceive(image, occasion)
        ctx = self.context_builder.build(
            self._retrieval_query(perception, occasion), n_rag=5
        )
        image_b64: str | None = None
        if self.vision:
            try:
                from fg.llm.base import encode_image

                image_b64 = encode_image(image)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not encode image for VLM (%s).", exc)
        messages = self._build_messages(perception, occasion, ctx, contract, image_b64)
        text = self.llm.chat(messages, max_tokens=320 if contract.depth == Depth.SURFACE else 900)

        source_set = {h.get("title", "") for h in perception.similar if h.get("title")} | {
            (c.get("metadata", {}).get("title")
             or c.get("metadata", {}).get("source", ""))
            for c in ctx.rag_chunks
        }
        source_set.discard("")
        return CapabilityResult(
            text=text,
            data={
                "garments": perception.garments, "occasion": occasion,
                "viewpoints": perception.viewpoints,
                "polarising": bool(perception.polarisation.get("flag")),
                "polarisation": perception.polarisation,
                "context_fit": perception.context_fit,
            },
            sources=sorted(source_set),
        )

    # ---- perception ---------------------------------------------------

    def _perceive(self, image: Any, occasion: str = "") -> Perception:
        """Runs the available vision components over *image*.

        Embeds the look once and reuses that vector for both similar-look
        retrieval and aesthetic scoring.
        """
        garments: list[str] = []
        similar: list[dict] = []
        score: int | None = None

        if self.segmenter is not None:
            try:
                garments = self.segmenter.labels(image)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Segmentation failed (%s).", exc)

        vec = None
        if self.embedder is not None:
            try:
                vec = self.embedder.encode_images([image])[0]
            except Exception as exc:  # noqa: BLE001
                logger.warning("Embedding failed (%s).", exc)

        if vec is not None and self.visual_index is not None:
            try:
                similar = self.visual_index.search(vec, top_k=5)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Visual retrieval failed (%s).", exc)

        if vec is not None and self.aesthetic_scorer is not None:
            try:
                score = self.aesthetic_scorer.score_100(vec)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Aesthetic scoring failed (%s).", exc)

        techniques: list[tuple[str, str, float]] = []
        details: list[tuple[str, str, float]] = []
        moves: list[tuple[str, str, float]] = []
        if vec is not None and self.styling_detector is not None:
            try:
                techniques = self.styling_detector.detect(vec, k=5, kind="technique")
                details = self.styling_detector.detect(vec, k=6, kind="detail")
                moves = self.styling_detector.detect(vec, k=4, kind="move")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Styling detection failed (%s).", exc)

        movements: list[tuple[str, float]] = []
        if vec is not None and self.movement_matcher is not None:
            try:
                movements = self.movement_matcher.match(vec, top_k=3)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Movement matching failed (%s).", exc)

        viewpoints: list[tuple[str, float]] = []
        polarisation: dict[str, Any] = {}
        context_fit: dict[str, Any] | None = None
        if vec is not None and self.style_viewpoints is not None:
            try:
                viewpoints = self.style_viewpoints.profile(vec, top_k=3)
                polarisation = self.style_viewpoints.polarisation(vec)
                context_fit = self.style_viewpoints.context_fit(vec, occasion)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Style viewpoints failed (%s).", exc)

        associations: list[dict] = []
        if vec is not None and self.kg_linker is not None:
            try:
                associations = self.kg_linker.link(vec, top_k=3)
            except Exception as exc:  # noqa: BLE001
                logger.warning("KG linking failed (%s).", exc)

        rw_designers: list[tuple[str, float]] = []
        rw_collections: list[tuple[str, float]] = []
        rw_lineage: list[str] = []
        rw_era: dict | None = None
        if vec is not None and self.runway_linker is not None:
            try:
                rw = self.runway_linker.link(vec)
                rw_designers = rw["designers"]
                rw_collections = rw["collections"]
                rw_era = rw.get("era")
                if self.kg is not None and rw_designers:
                    rw_lineage = self.kg.facts_as_text(rw_designers[0][0], limit=6)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Runway linking failed (%s).", exc)

        return Perception(
            garments=garments, similar=similar, aesthetic_score=score,
            movements=movements, associations=associations,
            runway_designers=rw_designers, runway_collections=rw_collections,
            runway_lineage=rw_lineage, runway_era=rw_era, viewpoints=viewpoints,
            polarisation=polarisation, context_fit=context_fit, techniques=techniques,
            details=details, moves=moves,
        )

    @staticmethod
    def _retrieval_query(perception: Perception, occasion: str) -> str:
        """Builds a styling-knowledge query from garments + occasion."""
        parts = list(perception.garments)
        if occasion:
            parts.append(occasion)
        parts.append("styling advice outfit")
        return " ".join(parts)

    # ---- prompt -------------------------------------------------------

    def _build_messages(
        self,
        perception: Perception,
        occasion: str,
        ctx: FusionContext,
        contract: OutputContract,
        image_b64: str | None = None,
    ) -> list[Message]:
        """Assembles the chat messages for the review.

        If *image_b64* is provided (vision mode), it is attached to the user
        message and the model is told to describe what it actually sees — the
        structured signals become *support*, not the source of truth.
        """
        seeing = image_b64 is not None
        vision_note = (
            "You can SEE the outfit photo below — describe the ACTUAL garments, "
            "colours, and details you observe. The detected labels and catalog "
            "references are noisy hints and may be WRONG; trust your eyes over "
            "them. Read the wearer's gender presentation and body from the photo "
            "and give advice that MATCHES it — do NOT default to womenswear items "
            "(pumps, dresses, necklaces) for a menswear look or vice versa. "
            if seeing else
            "You cannot see the image; work from the detected garments and "
            "references, and say what you'd want to confirm visually. "
        )
        system = (
            "You are FashionGraph's Personal Stylist — a warm, sharp-eyed stylist "
            "with real taste, who reviews an outfit honestly and constructively. "
            + vision_note + "Be encouraging but specific; never body-shame. "
            + STYLING_RUBRIC + " " + contract.style_directive()
            + " " + GROUNDING_DISCIPLINE
        )
        occasion_line = f"Occasion / context: {occasion}\n" if occasion else ""
        movement_line = (
            f"Aesthetic lineage (nearest art/architecture movements, evocative not "
            f"literal): {perception.movements_text()}. Use these as inspiration to "
            f"describe the look's design language — don't force them.\n"
            if perception.movements else ""
        )
        runway_block = (
            "\n## Nearest runway looks (image↔image match to REAL collections)\n"
            f"{perception.runway_text()}\n"
            "These are the actual runway looks your image is visually closest to. "
            "Your Design Lineage MUST be built from THESE named designers/"
            "collections only — cite them explicitly. Do NOT substitute a famous "
            "designer who is not in this list (e.g. do not say 'Phoebe Philo' "
            "unless listed). Speak of resemblance ('reads like…', 'traces to…'), "
            "never attribution.\n"
            if perception.runway_designers else ""
        )
        association_block = (
            "\n## Design-language associations (secondary, text-derived)\n"
            f"{perception.associations_text()}\n"
            "Weaker signal than the runway matches above; use only to enrich.\n"
            if perception.associations else ""
        )
        score_line = (
            f"Taste score (learned from studio pairwise judgments and street-style crowd votes with the poster's "
            f"popularity removed, blind to body shape — "
            f"it rates the garments, not the person): {perception.aesthetic_score}/100, "
            f"i.e. better than {perception.aesthetic_score}% of real street-style looks. "
            f"It is a WEAK signal: on held-out votes from real people it picks the preferred look only "
            f"~56% of the time (people agree with each other ~57–63%). Use it as a hint, let your own "
            f"reading of the photo decide, never let it override what you see, don't just repeat the "
            f"number, and never attribute it to the wearer's body.\n"
            if perception.aesthetic_score is not None else ""
        )
        technique_line = (
            f"Styling the detectors see (probabilities; hints, check against the photo) — "
            f"{perception.techniques_text()}. Comment on how these devices are used — whether the "
            f"asymmetry, drape, belt, collar or distressing is doing work for the look or fighting it. "
            f"Also judge the whole image: hair, makeup and accessories are part of the styling.\n"
            if (perception.techniques or perception.details or perception.moves) else ""
        )
        viewpoint_line = (
            f"Style reading (which fashion camps this look speaks to): "
            f"{perception.viewpoints_text()}\n"
            "If it's flagged polarising, say so honestly and explain who will love it "
            "and who won't — don't sand down a strong look into something safe. If an "
            "occasion fit is given, let it shape your verdict (what works for that "
            "setting, what to adjust).\n"
            if perception.viewpoints else ""
        )
        user = (
            f"## The look\n"
            f"Detected garments: {perception.garments_text()}\n"
            f"{score_line}{technique_line}{viewpoint_line}{movement_line}{occasion_line}"
            f"{runway_block}{association_block}\n"
            # With vision on, the model reads the real outfit; the (womenswear-
            # skewed) catalog matches only mislead, so we omit them.
            + ("" if seeing else
               f"## Visually similar catalog pieces\n{perception.similar_text()}\n\n")
            + f"## Styling knowledge (for grounding)\n"
            f"{ctx.knowledge_block() or '(none retrieved)'}\n\n"
            + self._task_block(contract)
        )
        user_msg = Message("user", user, images=[image_b64] if image_b64 else [])
        return [Message("system", system), user_msg]

    @staticmethod
    def _task_block(contract: OutputContract) -> str:
        """Depth-adaptive task — concise for sketches/simple looks, deep for rich ones."""
        common = (
            "## Task\nReview this look. Match the length to the subject: if it's a rough "
            "sketch, a single item, or thin on detail, keep it SHORT and don't over-read it. "
            "Go deeper only when there's genuinely more to say.\n"
        )
        if contract.depth == Depth.SURFACE:
            return common + (
                "Write one tight paragraph (3–5 sentences): the overall read, whether it "
                "suits the occasion if one is given, and 2 quick styling moves. "
                "No headers, no bullet lists."
            )
        return common + (
            "Cover only what earns its place — silhouette & proportion, colour, occasion "
            "fit, design lineage (resemblance not attribution, only if associations are "
            "given), what's working, and up to 3 concrete styling moves. Skip any section "
            "that would just be padding. Use short **bold** lead-ins, not big headers."
        )

    # ---- io -----------------------------------------------------------

    @staticmethod
    def _parse_request(request: Any) -> tuple[str, str]:
        """Splits a request into (image_path, occasion)."""
        if isinstance(request, dict):
            return str(request.get("image_path", "")), str(request.get("occasion", ""))
        return str(request), ""

    @staticmethod
    def _load_image(image_path: str) -> Any:
        """Loads a PIL image from *image_path*.

        Raises:
            FileNotFoundError: If the path is empty or unreadable.
        """
        if not image_path:
            raise FileNotFoundError("No image path provided.")
        try:
            from PIL import Image
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Pillow required: pip install Pillow") from exc
        return Image.open(image_path).convert("RGB")
