"""Tests for the trained designer-attribution head."""

from __future__ import annotations

import numpy as np

from fg.vision.runway_classifier import RunwayClassifier


class _FakeIndex:
    """Minimal VisualIndex stand-in: two linearly separable designers."""

    def __init__(self, n=40, d=16):
        rng = np.random.default_rng(0)
        a = rng.normal(0.5, 0.1, size=(n, d)); a[:, 0] += 2
        b = rng.normal(-0.5, 0.1, size=(n, d)); b[:, 0] -= 2
        self.embeddings = np.vstack([a, b]).astype(np.float32)
        self.metadata = ([{"designer": "House A"}] * n) + ([{"designer": "House B"}] * n)


def test_fit_predict_separable():
    head = RunwayClassifier.fit_from_index(_FakeIndex())
    # a point clearly in House A's region
    v = np.zeros(16, dtype=np.float32); v[0] = 3.0
    pred = head.predict(v, top_k=2)
    assert pred[0][0] == "House A"
    assert 0.0 <= pred[0][1] <= 1.0 and pred[0][1] >= pred[1][1]


def test_save_load_roundtrip(tmp_path):
    head = RunwayClassifier.fit_from_index(_FakeIndex())
    p = head.save(tmp_path / "head.npz")
    loaded = RunwayClassifier.load(p)
    v = np.zeros(16, dtype=np.float32); v[0] = -3.0
    assert loaded is not None
    assert loaded.predict(v)[0][0] == head.predict(v)[0][0] == "House B"
    assert loaded.classes == head.classes


def test_load_missing_returns_none(tmp_path):
    assert RunwayClassifier.load(tmp_path / "nope.npz") is None


def test_probabilities_sum_to_one():
    head = RunwayClassifier.fit_from_index(_FakeIndex())
    v = np.zeros(16, dtype=np.float32); v[0] = 1.0
    full = head.predict(v, top_k=99)
    assert abs(sum(p for _, p in full) - 1.0) < 0.02
