"""Tests for style viewpoints (polarisation + context fit) and look-review wiring."""

from __future__ import annotations

import numpy as np

from fg.vision.style_viewpoints import StyleViewpoints, VIEWPOINTS


class _OrthoEmbedder:
    """encode_texts → one orthonormal row per viewpoint (controllable affinities)."""

    def encode_texts(self, texts):
        return np.eye(len(VIEWPOINTS), dtype=np.float32)


def _sv():
    return StyleViewpoints(_OrthoEmbedder())


def _onehot(sv, name):
    v = np.zeros(len(sv.names), dtype=np.float32)
    v[sv.names.index(name)] = 1.0
    return v


def test_polarisation_flags_divisive_camp():
    sv = _sv()
    pol = sv.polarisation(_onehot(sv, "avant-garde"))
    assert pol["flag"] is True
    assert pol["divisive_on"] == "avant-garde"
    assert "divide opinion" in pol["text"]


def test_consensus_look_not_polarising():
    sv = _sv()
    assert sv.polarisation(_onehot(sv, "classic"))["flag"] is False
    # a flat/uniform profile isn't polarising either
    assert sv.polarisation(np.ones(len(sv.names), dtype=np.float32))["flag"] is False


def test_profile_ranks_closest_viewpoint():
    sv = _sv()
    prof = sv.profile(_onehot(sv, "streetwear"), top_k=2)
    assert prof[0][0] == "streetwear"


def test_context_fit_rewards_matched_viewpoints():
    sv = _sv()
    good = sv.context_fit(_onehot(sv, "classic"), "job interview")
    assert good and good["score"] >= 60 and "classic" in good["rewards"]
    unknown = sv.context_fit(_onehot(sv, "classic"), "moon walk")
    assert unknown is None


def test_look_review_surfaces_polarising():
    from fg.brain.context_builder import ContextBuilder
    from fg.capabilities.personal_stylist.look_review import LookReview
    from fg.llm.base import LLM, Message

    class LLMStub(LLM):
        model = "fake"

        def __init__(self):
            self.msgs = []

        def chat(self, messages, *, temperature=None, max_tokens=None):
            self.msgs = messages
            return "Review."

    class EmbedStub:
        def encode_images(self, images, batch_size=32):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    class ViewpointsStub:
        def profile(self, vec, top_k=3):
            return [("avant-garde", 0.4), ("edgy", 0.3)]

        def polarisation(self, vec):
            return {"flag": True, "score": 80, "divisive_on": "avant-garde",
                    "text": "Leans avant-garde — this will divide opinion."}

        def context_fit(self, vec, occasion):
            return {"score": 35, "verdict": "a stretch", "rewards": ["classic"],
                    "text": "For interview, this reads a stretch (rewards classic)."}

    r = LookReview(LLMStub(), embedder=EmbedStub(), style_viewpoints=ViewpointsStub(),
                   context_builder=ContextBuilder(None))
    result = r.review(object(), occasion="interview")
    assert result.data["polarising"] is True
    assert result.data["context_fit"]["verdict"] == "a stretch"
    # the style reading reached the prompt
    _system, user = r.llm.msgs
    assert "avant-garde" in user.content and "divide opinion" in user.content


def test_look_card_badges_polarising():
    from fg.brain.cards import build_look_card
    data = {"polarising": True, "viewpoints": [("avant-garde", 0.4)],
            "polarisation": {"text": "divides opinion"},
            "context_fit": {"verdict": "a stretch", "score": 35, "text": "..."}}
    card = build_look_card("Review text", ["Jacket"], ["src"], data)
    assert card["polarising"] is True
    assert card["viewpoints"] == ["avant-garde"]
    assert card["occasion_fit"]["verdict"] == "a stretch"
