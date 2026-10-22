"""Style viewpoints — read a look through competing fashion camps.

A single aesthetic score can't say *whether people will agree*. This reads a look
against a set of named fashion **viewpoints** (minimal, maximal, classic,
avant-garde, street, polished, …) as text anchors in the shared SigLIP space — no
training, no dataset — and derives two product signals:

* **Polarisation** — does the look commit hard to a divisive camp (avant-garde,
  maximal, deconstructed, loud)? If so it "will divide opinion", and we can say
  *why* (which camp loves it, which won't).
* **Context fit** — given an occasion, how well does the look match the viewpoints
  that occasion rewards (interview → classic/polished; party → bold/glam)?

Honest framing: this is zero-shot and interpretable, a *reading*, not a verdict —
the same discipline as :mod:`fg.vision.aesthetic_movements`.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

#: Fashion viewpoints as visual-quality descriptors (embed well in image-text space).
VIEWPOINTS: dict[str, str] = {
    "minimalist": "minimal, reductive, clean lines, tonal, unadorned, quiet, understated",
    "maximalist": "maximal, layered, bold clashing colour, pattern on pattern, more is more",
    "classic": "timeless, tailored, refined, elegant, conservative, polished, proportion",
    "avant-garde": "experimental, conceptual, unconventional, directional, challenging, sculptural",
    "streetwear": "casual street, oversized, sneakers, hype, urban, relaxed, utilitarian",
    "romantic": "soft, flowing, feminine, delicate, floral, draped, pretty",
    "edgy": "dark, rebellious, leather, hardware, punk, tough, deconstructed",
    "glam": "glamorous, sexy, sparkle, body-conscious, statement, night-out, luxe",
    "preppy": "preppy, collegiate, neat, coordinated, wholesome, heritage",
    "normcore": "plain, basic, inoffensive, functional, unremarkable, safe everyday",
}

#: Camps where strong commitment genuinely splits opinion (vs consensus-safe poles).
DIVISIVE: frozenset[str] = frozenset({"maximalist", "avant-garde", "edgy", "glam"})

#: Occasion cue → the viewpoints that occasion rewards (context-conditional fit).
OCCASION_VIEWPOINTS: dict[str, tuple[str, ...]] = {
    "interview": ("classic", "minimalist", "preppy"),
    "work": ("classic", "minimalist", "preppy"),
    "office": ("classic", "minimalist", "preppy"),
    "business": ("classic", "minimalist"),
    "wedding": ("classic", "romantic", "glam"),
    "party": ("glam", "maximalist", "edgy"),
    "night out": ("glam", "edgy", "maximalist"),
    "date": ("romantic", "glam", "classic"),
    "casual": ("streetwear", "normcore", "minimalist"),
    "weekend": ("streetwear", "normcore", "casual"),
    "editorial": ("avant-garde", "maximalist", "glam"),
    "runway": ("avant-garde", "maximalist"),
    "festival": ("maximalist", "streetwear", "edgy"),
    "gym": ("streetwear", "normcore"),
}


class StyleViewpoints:
    """Reads a look embedding against fashion viewpoints (zero-shot text anchors).

    Attributes:
        names: Viewpoint names in prototype order.
        prototypes: L2-normalised text-embedding matrix ``(V, D)``.
    """

    def __init__(self, embedder: Any, viewpoints: dict[str, str] | None = None) -> None:
        self._viewpoints = viewpoints or VIEWPOINTS
        self.names = list(self._viewpoints.keys())
        protos = np.asarray(
            embedder.encode_texts([f"{n}: {d}" for n, d in self._viewpoints.items()]),
            dtype=np.float32)
        norms = np.linalg.norm(protos, axis=1, keepdims=True)
        self.prototypes = protos / np.clip(norms, 1e-8, None)
        logger.info("StyleViewpoints ready: %d viewpoints.", len(self.names))

    # -- core ---------------------------------------------------------------
    def _affinities(self, look_vec: np.ndarray) -> dict[str, float]:
        q = np.asarray(look_vec, dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        sims = self.prototypes @ q
        return {self.names[i]: float(sims[i]) for i in range(len(self.names))}

    @staticmethod
    def _zscore(aff: dict[str, float]) -> dict[str, float]:
        vals = np.array(list(aff.values()), dtype=np.float32)
        mu, sd = float(vals.mean()), float(vals.std()) or 1e-6
        return {k: (v - mu) / sd for k, v in aff.items()}

    def profile(self, look_vec: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        """Nearest viewpoints to a look (name, cosine), best first."""
        aff = self._affinities(look_vec)
        return sorted(((k, round(v, 4)) for k, v in aff.items()),
                      key=lambda kv: kv[1], reverse=True)[:top_k]

    def polarisation(self, look_vec: np.ndarray) -> dict:
        """Will the look divide opinion?

        Looks peaky toward a *divisive* camp (strong positive z-score) polarise;
        looks that sit mid across camps, or lean consensus-safe, don't.

        Returns ``{score 0-100, flag, divisive_on, loved_by, text}``.
        """
        z = self._zscore(self._affinities(look_vec))
        top = max(z, key=z.get)
        div_peak = max((z[k] for k in DIVISIVE if k in z), default=0.0)
        # commitment to the strongest divisive camp, squashed to 0-100
        score = max(0, min(100, round(40 * div_peak)))
        flag = score >= 50 and top in DIVISIVE
        loved_by = [k for k, v in sorted(z.items(), key=lambda kv: -kv[1])[:2] if v > 0.5]
        safe = [k for k in ("classic", "minimalist", "normcore", "preppy") if z.get(k, 0) < -0.3]
        text = ""
        if flag:
            camp = ", ".join(loved_by) or top
            against = ", ".join(safe) or "more classic tastes"
            text = f"Leans {camp} — this will divide opinion ({against} won't be won over)."
        return {"score": score, "flag": flag, "divisive_on": top if top in DIVISIVE else None,
                "loved_by": loved_by, "text": text}

    def context_fit(self, look_vec: np.ndarray, occasion: str) -> dict | None:
        """How well the look matches the viewpoints an occasion rewards.

        Returns ``None`` if the occasion isn't recognised. Otherwise
        ``{score 0-100, rewards, matched, text}``.
        """
        if not occasion:
            return None
        key = occasion.strip().lower()
        rewards = next((v for cue, v in OCCASION_VIEWPOINTS.items() if cue in key), None)
        if not rewards:
            return None
        z = self._zscore(self._affinities(look_vec))
        matched = [(vp, round(z.get(vp, 0.0), 2)) for vp in rewards]
        mean_z = float(np.mean([z.get(vp, 0.0) for vp in rewards]))
        score = max(0, min(100, round(50 + 25 * mean_z)))
        verdict = ("well-suited" if score >= 60 else "a stretch" if score < 40 else "workable")
        text = (f"For {occasion}, this reads {verdict} "
                f"(rewards {', '.join(rewards)}).")
        return {"score": score, "rewards": list(rewards), "matched": matched,
                "verdict": verdict, "text": text}
