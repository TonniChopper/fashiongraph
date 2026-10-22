"""Tests for outfit compatibility (Polyvore goes_with)."""

from __future__ import annotations

from fg.capabilities.personal_stylist.compatibility import (
    CompatibilityEngine,
    OutfitCompatibility,
)

# Tiny deterministic table: Jeans↔Sweaters strong, Jeans↔Gowns absent.
TABLE = {
    "source": "polyvore",
    "n_outfits": 100,
    "categories": {"Jeans": 40, "Sweaters": 30, "Ankle Booties": 35, "Gowns": 10, "Clutches": 12},
    "complements": {
        "Jeans": [
            {"category": "Sweaters", "lift": 2.5, "cond": 0.6, "pmi": 0.9, "support": 24},
            {"category": "Ankle Booties", "lift": 1.8, "cond": 0.5, "pmi": 0.6, "support": 20},
        ],
        "Sweaters": [
            {"category": "Jeans", "lift": 2.5, "cond": 0.8, "pmi": 0.9, "support": 24},
            {"category": "Ankle Booties", "lift": 1.6, "cond": 0.4, "pmi": 0.47, "support": 14},
        ],
        "Ankle Booties": [
            {"category": "Jeans", "lift": 1.8, "cond": 0.57, "pmi": 0.6, "support": 20},
            {"category": "Sweaters", "lift": 1.6, "cond": 0.46, "pmi": 0.47, "support": 14},
        ],
        "Gowns": [
            {"category": "Clutches", "lift": 3.2, "cond": 0.9, "pmi": 1.16, "support": 9},
        ],
        "Clutches": [
            {"category": "Gowns", "lift": 3.2, "cond": 0.75, "pmi": 1.16, "support": 9},
        ],
    },
}


def _engine() -> CompatibilityEngine:
    return CompatibilityEngine(TABLE)


def test_ready_and_empty():
    assert _engine().ready is True
    assert CompatibilityEngine({}).ready is False


def test_complete_the_look_aggregates_and_excludes_present():
    eng = _engine()
    sugg = eng.complete_the_look(["Jeans"], top_k=5)
    cats = [s.category for s in sugg]
    assert "Sweaters" in cats and "Ankle Booties" in cats
    assert "Jeans" not in cats  # present category excluded
    # Sweaters (lift 2.5) ranks above Ankle Booties (lift 1.8)
    assert cats.index("Sweaters") < cats.index("Ankle Booties")


def test_complete_the_look_combines_evidence():
    # A candidate complementing both held items outranks one complementing just one.
    eng = _engine()
    sugg = eng.complete_the_look(["Jeans", "Sweaters"], top_k=5)
    top = sugg[0]
    assert top.category == "Ankle Booties"
    assert set(top.because) == {"Jeans", "Sweaters"}


def test_score_outfit_coherent_vs_unknown():
    eng = _engine()
    score = eng.score_outfit(["Jeans", "Sweaters", "Ankle Booties"])
    assert score["coherence"] is not None and 0 <= score["coherence"] <= 100
    assert score["n_pairs"] == 3
    # unknown categories are reported, not silently dropped
    s2 = eng.score_outfit(["Jeans", "Flux Capacitor"])
    assert s2["unknown"] == ["Flux Capacitor"]


def test_resolve_free_text():
    eng = _engine()
    # alias + plural + punctuation; long phrase beats generic word
    assert eng.resolve("what goes with my jeans and ankle boots?") == ["Ankle Booties", "Jeans"] \
        or set(eng.resolve("what goes with my jeans and ankle boots?")) == {"Ankle Booties", "Jeans"}
    assert eng.resolve("nothing relevant here") == []


def test_capability_string_and_dict():
    cap = OutfitCompatibility(_engine())
    r1 = cap.run("what pairs with jeans?")
    assert "Sweaters" in r1.text and r1.sources == ["polyvore"]
    r2 = cap.run({"have": ["Jeans"], "outfit": ["Jeans", "Sweaters"]})
    assert r2.data["suggestions"] and r2.data["score"]["coherence"] is not None


def test_capability_not_ready_message():
    cap = OutfitCompatibility(CompatibilityEngine({}))
    out = cap.run({"have": ["Jeans"]})
    assert out.data["ready"] is False and "build_goes_with" in out.text


def test_agent_goes_with_tool():
    from fg.brain.agent import ReActAgent

    class StubLLM:
        def __init__(self):
            self.n = 0

        def chat(self, messages, **kw):
            self.n += 1
            if self.n == 1:
                return "Action: goes_with[jeans]"
            return "Final: Add a sweater."

    agent = ReActAgent(StubLLM(), compat=OutfitCompatibility(_engine()))
    res = agent.run("what goes with jeans?")
    assert res.answer == "Add a sweater."
    assert res.trace and "goes_with" in res.trace[0]
    # a typed compatibility card is emitted to the canvas
    compat_cards = [c for c in res.cards if c["type"] == "compatibility"]
    assert compat_cards and compat_cards[0]["suggestions"]
