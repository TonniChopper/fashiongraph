"""Runway visual grounding — the multimodal-KG bridge.

Builds a visual index over labeled runway imagery (``data/raw/vogue_runway/``,
~2.2k images across ~11 houses, each with designer/collection/season labels),
then links a user's look to the *nearest real runway looks* by image↔image
similarity — and traverses the KG from the matched designers for lineage.

This replaces Path A's lossy image↔text matching with image↔image against actual
collections, so "reads minimalist" becomes "nearest to Marni FW-26 / Rick Owens".
Also the substrate for per-node visual centroids (the multimodal KG node).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from fg.config import settings
from fg.vision.index import VisualIndex

logger: logging.Logger = logging.getLogger(__name__)


def _default_runway_index_path() -> Path:
    return settings.embeddings_dir / settings.runway_index_name


def build_runway_index(
    embedder: Any,
    source_root: str | Path | None = None,
    out_path: str | Path | None = None,
    limit: int | None = None,
    batch_size: int = 64,
) -> Path:
    """Embeds labeled runway images into a ``VisualIndex``.

    Reads each look's JSON sidecar (``designer``, ``show``, ``season``,
    ``type``), loads the matching image, embeds with the fashion embedder, and
    saves an ``.npz`` index.

    Args:
        embedder: A ready ``FashionEmbedder``.
        source_root: Runway dir; defaults to ``data/raw/vogue_runway``.
        out_path: Index path; defaults to the configured runway index.
        limit: Optional cap on images.
        batch_size: Embedding batch size.

    Returns:
        Path of the written index.

    Raises:
        FileNotFoundError: If no runway JSON sidecars are found.
        RuntimeError: If Pillow is unavailable.
    """
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Need Pillow: pip install Pillow") from exc

    root = Path(source_root) if source_root else settings.data_dir / "raw" / "vogue_runway"
    jsons = sorted(root.rglob("*.json"))
    if not jsons:
        raise FileNotFoundError(f"No runway JSON sidecars under {root}.")

    vecs: list[np.ndarray] = []
    metas: list[dict] = []
    buf_imgs: list[Any] = []
    buf_meta: list[dict] = []
    seen = 0

    def _flush() -> None:
        if buf_imgs:
            vecs.append(embedder.encode_images(buf_imgs, batch_size=batch_size))
            metas.extend(buf_meta)
            buf_imgs.clear()
            buf_meta.clear()

    for jp in jsons:
        try:
            info = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        img_path = jp.with_suffix(".png")
        if not img_path.exists():
            # Fall back to the path recorded in the JSON.
            rec = info.get("image_path")
            img_path = (settings.repo_root / rec) if rec else img_path
        if not img_path.exists():
            continue
        try:
            buf_imgs.append(Image.open(img_path).convert("RGB"))
        except Exception:  # noqa: BLE001
            continue
        buf_meta.append({
            "source": "runway",
            "designer": info.get("designer", ""),
            "show": info.get("show", ""),
            "season": info.get("season", ""),
            "type": info.get("type", ""),
            "title": f"{info.get('designer','')} — {info.get('show','')}",
        })
        seen += 1
        if len(buf_imgs) >= batch_size:
            _flush()
            logger.info("Embedded %d runway looks…", seen)
        if limit is not None and seen >= limit:
            break
    _flush()

    if not vecs:
        raise RuntimeError("No runway images embedded.")
    index = VisualIndex(np.concatenate(vecs, axis=0), metas)
    return index.save(out_path or _default_runway_index_path())


class RunwayLinker:
    """Links a look to nearest runway designers/collections (image↔image).

    Attributes:
        index: The runway ``VisualIndex``.
    """

    def __init__(self, index_path: str | Path | None = None, classifier: Any | None = None) -> None:
        """Loads the runway visual index (and, if present, the designer head).

        Args:
            index_path: Path to the runway ``.npz``; defaults to config.
            classifier: Optional ``RunwayClassifier``; auto-loaded if ``None`` and
                a trained head exists (falls back to k-NN voting otherwise).

        Raises:
            FileNotFoundError: If the index is missing.
        """
        head_path = None
        if index_path is None:
            from fg.vision.runway_archive import archive_head_path, archive_index_path
            if archive_index_path().exists():             # the 89k-look archive, when built
                index_path, head_path = archive_index_path(), archive_head_path()
        self.index = VisualIndex.load(index_path or _default_runway_index_path())
        if classifier is None:
            try:
                from fg.vision.runway_classifier import RunwayClassifier
                classifier = RunwayClassifier.load(head_path)
            except Exception as exc:  # noqa: BLE001
                logger.info("runway designer head not loaded (%s) — using k-NN vote.", exc)
                classifier = None
        self.classifier = classifier

    def link(self, look_vec: np.ndarray, top_k: int = 12, n_designers: int = 3) -> dict:
        """Finds nearest runway looks and attributes designers/collections.

        Designers come from the trained linear head when available (it beats
        k-NN voting on the honest cross-collection metric); collections always
        come from nearest-neighbour matches. Both degrade to k-NN voting if the
        head is absent.

        Returns:
            ``{"designers": [(name, score)], "collections": [(show, score)],
            "nearest": [hit, …], "attribution": "head" | "knn", "era": {...} | None}``;
            ``era`` is the median year of the 25 nearest dated looks of the top house.
        """
        hits = self.index.search(look_vec, top_k=top_k)
        by_designer: dict[str, float] = defaultdict(float)
        by_collection: dict[str, float] = defaultdict(float)
        for h in hits:
            d = h.get("designer") or "unknown"
            by_designer[d] += h["score"]
            show = h.get("title") or h.get("show") or d
            by_collection[show] += h["score"]

        q = np.asarray(look_vec, dtype=np.float32).reshape(-1)
        use_head = (self.classifier is not None
                    and getattr(self.classifier, "coef", None) is not None
                    and self.classifier.coef.shape[1] == q.shape[0])
        if use_head:
            designers = self.classifier.predict(q, top_k=n_designers)
            attribution = "head"
        else:
            designers = [(d, round(s, 3)) for d, s in
                         sorted(by_designer.items(), key=lambda kv: -kv[1])[:n_designers]]
            attribution = "knn"
        collections = sorted(by_collection.items(), key=lambda kv: -kv[1])[:n_designers]
        era = None
        if any(h.get("year", -1) > 0 for h in hits):
            from fg.vision.runway_archive import estimate_era
            wide = self.index.search(look_vec, top_k=max(top_k, 25))
            era = estimate_era(wide, designers[0][0] if designers else None)
            if era is not None and designers:
                try:
                    from fg.kg.temporal import explain_look
                    era["why"] = explain_look(look_vec, designers[0][0])
                except Exception as exc:  # noqa: BLE001
                    logger.info("no signature explanation (%s)", exc)
        return {
            "designers": designers,
            "collections": [(c, round(s, 3)) for c, s in collections],
            "nearest": hits[:5],
            "attribution": attribution,
            "era": era,
        }
