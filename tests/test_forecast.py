"""Tests for trend forecasting (VISUELLE attribute-KNN trajectories)."""

from __future__ import annotations

import csv
import os
import tempfile

from fg.capabilities.understand.trend_forecast import (
    Product,
    TrendForecast,
    TrendForecaster,
    load_visuelle,
    parse_forecast_query,
)


def _curve(front: bool) -> list[float]:
    base = [max(0.01, (1.2 - 0.1 * w) if front else (0.3 + 0.08 * w)) for w in range(12)]
    s = sum(base)
    return [b / s for b in base]


def _forecaster() -> TrendForecaster:
    prods = [Product("coat", "black", "wool", "AW", _curve(False), 700.0) for _ in range(60)]
    prods += [Product("dress", "red", "cotton", "SS", _curve(True), 250.0) for _ in range(60)]
    return TrendForecaster(prods)


def test_not_ready_when_empty():
    assert TrendForecaster([]).ready is False
    assert TrendForecaster([]).forecast({"category": "coat"}) == {"ready": False}


def test_forecast_shape_and_demand():
    f = _forecaster()
    coat = f.forecast({"category": "coat", "fabric": "wool"})
    dress = f.forecast({"category": "dress"})
    # coat sells more (higher totals) and builds toward winter; dress is front-loaded
    assert coat["demand"] == "high" and coat["shape"] == "building"
    assert coat["peak_week"] >= 9
    assert dress["shape"] == "front-loaded" and dress["peak_week"] <= 2
    assert coat["volume_index"] > dress["volume_index"]
    assert len(coat["trajectory"]) == 12
    # trajectory is a normalised distribution (sums ≈ 1)
    assert abs(sum(coat["trajectory"]) - 1.0) < 0.05


def test_insufficient_neighbours():
    f = _forecaster()
    out = f.forecast({"category": "spacesuit"})
    assert out["ready"] is True and out["confidence"] == "insufficient"


def test_parse_forecast_query():
    assert parse_forecast_query("forecast a wool coat for winter") == {
        "category": "coat", "color": "", "fabric": "wool", "season": "AW"}
    p = parse_forecast_query("will my red silk dress sell this spring")
    assert p["color"] == "red" and p["fabric"] == "silk" and p["season"] == "SS"
    assert "dress" in p["category"]


def test_capability_text_and_not_ready():
    cap = TrendForecast(_forecaster())
    r = cap.run({"category": "coat", "fabric": "wool", "season": "AW"})
    assert "demand high" in r.text and r.sources == ["visuelle"]
    assert r.data["trajectory"]
    nr = TrendForecast(TrendForecaster([])).run({"category": "coat"})
    assert nr.data["ready"] is False and "VISUELLE" in nr.text


def test_loader_tolerant_parsing():
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "train.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "color", "fabric", "season"] + [str(i) for i in range(12)])
        w.writerow(["coat", "black", "wool", "AW"] + list(range(1, 13)))
    prods = load_visuelle(d)
    assert len(prods) == 1
    assert abs(sum(prods[0].curve) - 1.0) < 1e-6  # normalised
    assert prods[0].total == sum(range(1, 13))


def test_agent_forecast_tool_emits_card():
    from fg.brain.agent import ReActAgent

    class StubLLM:
        def __init__(self):
            self.n = 0

        def chat(self, messages, **kw):
            self.n += 1
            return "Action: forecast[wool coat for winter]" if self.n == 1 else "Final: Strong pick."

    agent = ReActAgent(StubLLM(), forecaster=TrendForecast(_forecaster()))
    res = agent.run("will a wool winter coat sell?")
    assert res.answer == "Strong pick."
    cards = [c for c in res.cards if c["type"] == "forecast"]
    assert cards and len(cards[0]["trajectory"]) == 12
