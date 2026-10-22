"""Designer attribution head — a trained classifier over frozen runway features.

The original linker attributes a look to a designer by *k-NN vote*: retrieve the
nearest runway images and sum their similarities per house. That's a weak
baseline. A linear classifier (logistic regression) trained on the frozen
FashionSigLIP embeddings of the runway set learns house-separating directions
instead of trusting the single nearest look — and measurably beats k-NN on the
honest, collection-disjoint split (see ``scripts/eval_runway_attribution.py``):

    top-1  top-3  top-5   (mean over 15 collection-disjoint splits)
    knn-vote   0.235  0.473  0.535
    this head  0.252  0.537  0.722

Training needs scikit-learn; *inference is pure numpy* (we persist the linear
weights), so the product loads the head with no sklearn dependency and falls back
to k-NN if the head isn't present.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

DEFAULT_HEAD = "runway_designer_head.npz"


def _default_head_path() -> Path:
    from fg.config import settings
    return settings.embeddings_dir / DEFAULT_HEAD


class RunwayClassifier:
    """Linear designer head over frozen embeddings (train with sklearn, run with numpy).

    Attributes:
        classes: Designer names in weight-row order.
        coef: Weight matrix ``(C, D)``.
        intercept: Bias ``(C,)``.
    """

    def __init__(self, classes: list[str], coef: np.ndarray, intercept: np.ndarray) -> None:
        self.classes = list(classes)
        self.coef = np.asarray(coef, dtype=np.float32)
        self.intercept = np.asarray(intercept, dtype=np.float32)

    # -- training (needs sklearn) -----------------------------------------
    @classmethod
    def fit_from_index(cls, index: Any, *, C: float = 5.0, label_key: str = "designer") -> "RunwayClassifier":
        """Fits a logistic-regression head on a runway ``VisualIndex``."""
        from sklearn.linear_model import LogisticRegression

        X = np.asarray(index.embeddings, dtype=np.float32)
        y = np.array([m.get(label_key, "?") for m in index.metadata])
        clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced")
        clf.fit(X, y)
        coef, intercept = clf.coef_, clf.intercept_
        if coef.shape[0] == 1:  # binary: sklearn stores one row — expand to 2 for softmax
            coef = np.vstack([-coef[0], coef[0]])
            intercept = np.array([-intercept[0], intercept[0]])
        return cls(list(clf.classes_), coef.astype(np.float32), intercept.astype(np.float32))

    # -- persistence (numpy only) -----------------------------------------
    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else _default_head_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, classes=np.array(self.classes), coef=self.coef, intercept=self.intercept)
        return p

    @classmethod
    def load(cls, path: str | Path | None = None) -> "RunwayClassifier | None":
        p = Path(path) if path else _default_head_path()
        if not p.exists():
            return None
        d = np.load(p, allow_pickle=True)
        return cls([str(c) for c in d["classes"]], d["coef"], d["intercept"])

    # -- inference (numpy) ------------------------------------------------
    def predict(self, vec: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        """Returns ``(designer, probability)`` pairs, best first."""
        q = np.asarray(vec, dtype=np.float32).reshape(-1)
        logits = self.coef @ q + self.intercept
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        order = np.argsort(-p)[:top_k]
        return [(self.classes[i], round(float(p[i]), 3)) for i in order]
