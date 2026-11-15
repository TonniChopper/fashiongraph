"""Taste head — a body-blind "does this look good" signal for the stylist.

A linear Bradley-Terry utility over the frozen fashion embedding, trained on the Surrey
human pairwise judgments ("which of these two looks better") with the protocol of the
taste study (``experiments/RESULTS_V2.md``):

* **Body-blind.** Surrey shows every outfit on four body shapes, so the embedding can be
  split into an outfit part and a body part. The head is fitted on the outfit part only and,
  at inference, the body subspace is projected out of the image embedding first. A head
  trained on raw Surrey embeddings partly learns a preference for body types; this one
  ranks the garments, not the person wearing them.
* **What it costs.** On held-out base photographs a plain frozen-embedding head reaches 0.64 on
  individual votes but scores apple-shaped bodies at the 37th percentile and column-shaped at
  the 58th. This head reaches 0.61 overall, the same 0.62 on pairs with the same body, and
  scores all four body shapes at the 48th–51st percentile. The difference is the body
  preference in the votes, which a stylist should not inherit.
* **Calibrated as a percentile.** ``score`` is the share of the 1,064 reference looks the
  utility beats, so "72/100" reads as "better than 72% of the reference looks".

Runtime inference is pure numpy. Training lives in ``fg.training.train_taste_head``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from fg.config import settings

logger: logging.Logger = logging.getLogger(__name__)


def _default_head_path() -> Path:
    """Default location of the trained taste head."""
    return settings.embeddings_dir / "taste_head.npz"


class TasteHead:
    """Body-blind linear taste utility with percentile calibration.

    Attributes:
        mean: Embedding mean used for centring, shape ``(D,)``.
        body_basis: Orthonormal basis of the body subspace, shape ``(D, K)`` (may be ``K = 0``).
        w: Utility weights in centred, body-projected embedding space, shape ``(D,)``.
        reference: Sorted utilities of the reference looks, used for the percentile.
        input_dim: Expected embedding dimensionality.
    """

    def __init__(self, mean: np.ndarray, body_basis: np.ndarray, w: np.ndarray,
                 reference: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        self.input_dim = self.mean.shape[0]
        self.body_basis = np.asarray(body_basis, dtype=np.float64).reshape(self.input_dim, -1)
        self.w = np.asarray(w, dtype=np.float64).reshape(-1)
        self.reference = np.sort(np.asarray(reference, dtype=np.float64).reshape(-1))

    def remove_body(self, embedding: np.ndarray) -> np.ndarray:
        """Centres an embedding and projects out the body subspace."""
        x = np.asarray(embedding, dtype=np.float64).reshape(-1) - self.mean
        if self.body_basis.shape[1]:
            x = x - self.body_basis @ (self.body_basis.T @ x)
        return x

    def utility(self, embedding: np.ndarray) -> float:
        """Raw Bradley-Terry utility; differences give log-odds of preference."""
        return float(self.remove_body(embedding) @ self.w)

    def prefer(self, a: np.ndarray, b: np.ndarray) -> float:
        """Probability that look ``a`` is preferred to look ``b``."""
        return float(1.0 / (1.0 + np.exp(-(self.utility(a) - self.utility(b)))))

    def score(self, embedding: np.ndarray) -> float:
        """Share of reference looks this look beats, in ``[0, 1]``."""
        if not len(self.reference):
            return 0.5
        u = self.utility(embedding)
        return float(np.searchsorted(self.reference, u, side="right") / len(self.reference))

    def score_100(self, embedding: np.ndarray) -> int:
        """The percentile score as an integer 0–100."""
        return int(round(self.score(embedding) * 100))

    def save(self, path: str | Path | None = None) -> Path:
        """Saves the head to a ``.npz`` file."""
        p = Path(path) if path else _default_head_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, mean=self.mean, body_basis=self.body_basis, w=self.w, reference=self.reference)
        return p

    @classmethod
    def load(cls, path: str | Path | None = None) -> "TasteHead":
        """Loads a trained head.

        Raises:
            FileNotFoundError: If the file is missing.
        """
        p = Path(path) if path else _default_head_path()
        if not p.exists():
            raise FileNotFoundError(
                f"Taste head not found: {p}. Train it with "
                f"`python -m fg.training.train_taste_head`."
            )
        d = np.load(p, allow_pickle=False)
        return cls(d["mean"], d["body_basis"], d["w"], d["reference"])
