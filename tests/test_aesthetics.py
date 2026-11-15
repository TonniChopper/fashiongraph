"""Tests for the body-blind taste head, its trainer and its wiring into look review."""

import numpy as np

from fg.brain.context_builder import ContextBuilder
from fg.capabilities.personal_stylist.look_review import LookReview
from fg.llm.base import LLM, Message  # noqa: F401
from fg.training.train_taste_head import fit_head
from fg.vision.aesthetics import TasteHead


def _head(dim=4):
    body = np.zeros((dim, 1)); body[0, 0] = 1.0           # axis 0 is "body"
    w = np.array([5.0, 1.0, 0.0, 0.0][:dim])
    ref = np.linspace(-2, 2, 101)
    return TasteHead(np.zeros(dim), body, w, ref)


def test_score_in_unit_interval_and_int_100():
    h = _head()
    assert 0.0 <= h.score(np.ones(4)) <= 1.0
    v = h.score_100(np.ones(4))
    assert isinstance(v, int) and 0 <= v <= 100


def test_body_direction_is_ignored():
    h = _head()
    a = np.array([0.0, 0.5, 0.0, 0.0])
    b = a.copy(); b[0] = 10.0                              # same outfit, very different "body"
    assert h.utility(a) == h.utility(b)
    assert h.prefer(a, b) == 0.5


def test_score_is_percentile_of_reference():
    h = _head()
    assert h.score_100(np.array([0.0, 2.5, 0, 0])) == 100
    assert h.score_100(np.array([0.0, -2.5, 0, 0])) == 0
    assert abs(h.score(np.array([0.0, 0.0, 0, 0])) - 0.5) < 0.02


def test_save_load_roundtrip(tmp_path):
    h = _head()
    loaded = TasteHead.load(h.save(tmp_path / "head.npz"))
    e = np.array([0.3, -0.2, 0.1, 0.4])
    assert abs(loaded.utility(e) - h.utility(e)) < 1e-12
    assert loaded.score(e) == h.score(e)


def test_fit_head_learns_outfit_and_is_flat_over_bodies():
    # 40 base photos x 4 bodies; outfit quality lives on axis 1, body on axis 0, and the
    # votes prefer both a better outfit *and* body 0 — the head must keep only the outfit.
    rng = np.random.default_rng(0)
    nb, dim = 40, 6
    q = rng.normal(size=nb)
    base = np.repeat(np.arange(nb), 4); body = np.tile(np.arange(4), nb)
    E = rng.normal(scale=0.05, size=(nb * 4, dim))
    E[:, 1] += q[base]; E[:, 0] += body
    A = rng.integers(0, nb * 4, 4000); B = rng.integers(0, nb * 4, 4000)
    util = q[base] - 0.8 * body
    Y = (util[A] - util[B] + rng.logistic(size=4000) * 0.3 > 0).astype(float)
    h = fit_head(E, base, A, B, Y, np.ones(nb * 4, bool), k_outfit=3, k_body=1)
    u = np.array([h.utility(e) for e in E])
    assert np.corrcoef(u, q[base])[0, 1] > 0.9
    per_body = [np.mean([h.score(e) for e in E[body == b]]) for b in range(4)]
    assert max(per_body) - min(per_body) < 0.1


# ---- wiring into look review ----

class _CapturingLLM(LLM):
    model = "fake"

    def __init__(self):
        self.last_messages = []

    def chat(self, messages, *, temperature=None, max_tokens=None):
        self.last_messages = messages
        return "## Silhouette & proportion\nStrong line."


class _FakeEmbedder:
    def encode_images(self, images, batch_size=32):
        return np.ones((1, 4), dtype=np.float32)


def test_look_review_uses_taste_score():
    reviewer = LookReview(
        _CapturingLLM(),
        embedder=_FakeEmbedder(),
        aesthetic_scorer=_head(),
        context_builder=ContextBuilder(None),
    )
    reviewer.review(object(), occasion="")
    system, user = reviewer.llm.last_messages
    assert "/100" in user.content
    assert "blind to body shape" in user.content
    assert "proportion" in system.content.lower()
