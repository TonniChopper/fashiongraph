"""Tests for the ReAct agent + web-search helpers (no network, stub LLM)."""

from fg.brain.agent import ReActAgent
from fg.tools.web_search import _chunks, _clean_html


class _StubLLM:
    """Scripted LLM: emits the given replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages, **kw):
        self.calls += 1
        return self.replies.pop(0) if self.replies else "Final: done."

    def complete(self, *a, **k):
        return ""


class _FakeKG:
    def facts_as_text(self, entity, limit=20):
        return ["Dior founded_by Christian Dior", "Dior known_for New Look"]


def test_clean_html_strips_tags_and_scripts():
    out = _clean_html("<p>Dior <b>SS26</b></p><script>x=1</script> minimal")
    assert "Dior" in out and "SS26" in out and "x=1" not in out


def test_chunks_caps_windows():
    assert len(_chunks(" ".join(f"w{i}" for i in range(900)), size=350, max_chunks=2)) == 2


def test_agent_uses_kg_then_answers():
    llm = _StubLLM([
        "Thought: check the graph.\nAction: kg[Dior]",
        "Final: Dior was founded by Christian Dior.",
    ])
    res = ReActAgent(llm, kg=_FakeKG(), max_steps=4).run("Who founded Dior?")
    assert "Christian Dior" in res.answer
    assert res.steps == 2
    assert res.trace and res.trace[0].startswith("kg[Dior]")


def test_agent_direct_final_no_tool():
    llm = _StubLLM(["Final: Beige is a neutral tone."])
    res = ReActAgent(llm, kg=_FakeKG()).run("Is beige neutral?")
    assert "neutral" in res.answer.lower()
    assert res.steps == 1
    assert res.trace == []


def test_agent_forces_final_when_out_of_steps():
    # Always tries to act → never gives Final → loop must force an answer.
    llm = _StubLLM(["Action: kg[X]"] * 3 + ["Final: forced answer."])
    res = ReActAgent(llm, kg=_FakeKG(), max_steps=2).run("loop?")
    assert res.steps == 2
    assert "forced answer" in res.answer or res.answer  # non-empty


class _FakeIndexer:
    def __init__(self):
        self.docs = []

    def add_document(self, text, metadata):
        self.docs.append(metadata)
        return 1


def test_agent_ingest_collected_indexes():
    idx = _FakeIndexer()
    agent = ReActAgent(_StubLLM([]), kg=None, indexer=idx)
    agent._collected = [{"title": "t", "url": "http://x",
                         "snippet": "a fashion snippet with plenty of words " * 4}]
    stats = agent.ingest_collected(fetch_pages=False)   # snippets only → no network
    assert stats["chunks_indexed"] == 1
    assert idx.docs[0]["source"] == "web" and idx.docs[0]["url"] == "http://x"


def test_agent_ingest_noop_when_nothing_collected():
    assert ReActAgent(_StubLLM([]), kg=_FakeKG()).ingest_collected() == {}


def test_agent_dispatches_capability_tool():
    # step 1 → style tool (grounded LLM call), step 2 → final.
    llm = _StubLLM([
        "Thought: a brand.\nAction: brand[minimalist knitwear label]",
        "Charcoal, merino, quiet.",  # tool's grounded reply
        "Final: A minimalist knitwear label in charcoal merino.",
    ])
    res = ReActAgent(llm, kg=_FakeKG(), max_steps=3).run("define my brand")
    assert "charcoal" in res.answer.lower() or "minimalist" in res.answer.lower()
    assert res.trace and res.trace[0].startswith("brand[")


def test_agent_injects_selection_context():
    seen = {}

    class CapturingLLM:
        def chat(self, messages, **kw):
            seen["user"] = messages[-1].content
            return "Final: reviewed."
        def complete(self, *a, **k):
            return ""

    ReActAgent(CapturingLLM(), kg=_FakeKG()).run(
        "make it less formal", context="- (look) charcoal suit, white shirt")
    assert "Canvas selection" in seen["user"]
    assert "charcoal suit" in seen["user"] and "make it less formal" in seen["user"]


def test_agent_ignores_unknown_tool_as_final():
    # An unknown tool name is not a real action → treated as the answer.
    llm = _StubLLM(["Action: teleport[home]  — actually, beige is neutral."])
    res = ReActAgent(llm, kg=_FakeKG(), max_steps=2).run("?")
    assert "beige" in res.answer.lower()
    assert res.trace == []


def test_agent_sees_the_canvas_and_acts_on_it():
    seen, actions = {}, []

    class LLM:
        replies = ["Action: link[#2 > #1]", "Action: note[#3 | streetwear: oversized hoodie, chunky trainers]",
                   "Final: Threaded the trend into the outfit and noted it on the board."]

        def chat(self, messages, **kw):
            seen.setdefault("user", messages[1].content)
            return self.replies.pop(0)

    board = "#1 (outfit) Prada · Hermès, 606 €\n#2 (trend card) streetwear trends\n#3 (moodboard) soft armour"
    res = ReActAgent(LLM(), on_action=actions.append).run("link the trend to my moodboard", board=board)
    assert "[On the canvas]" in seen["user"] and "#3 (moodboard)" in seen["user"]
    assert actions == res.actions
    assert actions[0] == {"do": "link", "a": "2", "b": "1"}
    assert actions[1]["do"] == "note" and actions[1]["on"] == "3" and "hoodie" in actions[1]["text"]


def test_agent_rejects_unknown_canvas_numbers():
    llm = _StubLLM(["Action: link[#7 > #1]", "Final: ok."])
    res = ReActAgent(llm).run("?", board="#1 (outfit) x\n#2 (moodboard) y")
    assert res.actions == [] and "no #7" in res.trace[0]


def test_agent_runs_a_tool_once_and_replaces_a_second_card_of_the_same_kind():
    made = []
    llm = _StubLLM([
        "Action: trend[streetwear]",
        '{"topic": "streetwear", "score": 90, "verdict": "strong"}',
        "Action: trend[streetwear]",                       # exact repeat: not run again
        "Action: trend[streetwear 2026]",
        '{"topic": "streetwear 2026", "score": 85, "verdict": "still strong"}',
        "Final: Streetwear is still strong.",
    ])
    res = ReActAgent(llm, max_steps=6, on_card=made.append).run("streetwear trends today?")
    assert "Already done" in res.trace[1]
    assert len(res.cards) == 1 and res.cards[0]["topic"] == "streetwear 2026"
    assert made[0]["id"] == made[1]["id"]                 # the front end replaces the first card


def test_final_answer_drops_link_lists():
    llm = _StubLLM(["Final: Streetwear stays strong.\nSources:\n- https://a.com/x\n- [b](https://b.com)"])
    assert ReActAgent(llm).run("?").answer == "Streetwear stays strong."


class _ToolLLM:
    """A backend with native tool calling: scripted replies, the messages it was sent are kept."""

    def __init__(self, replies, fail=False):
        self.replies, self.fail, self.sent = list(replies), fail, []

    def chat(self, messages, **kw):                    # the capability cards still use plain chat
        return '{"topic": "streetwear", "score": 80, "verdict": "steady"}'

    def chat_tools(self, messages, tools, **kw):
        if self.fail:
            raise RuntimeError("this server has no tools")
        self.sent.append(list(messages))
        return self.replies.pop(0) if self.replies else {"content": "done"}


def _call(name, **args):
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def test_native_tool_calls_drive_the_canvas(monkeypatch):
    monkeypatch.setattr(ReActAgent, "_native_broken", False)
    actions = []
    llm = _ToolLLM([_call("link", **{"from": "#2", "to": "1"}), _call("dress", **{"from": ["#3", "#2"], "mood": "street"}),
                    {"content": "Threaded the trend into your outfit."}])
    res = ReActAgent(llm, on_action=actions.append).run("link it", board="#1 (outfit) a\n#2 (trend card) b\n#3 (moodboard) c")
    assert actions[0] == {"do": "link", "a": "2", "b": "1"}
    assert actions[1] == {"do": "dress", "from": ["3", "2"], "mood": "street"}
    assert res.answer == "Threaded the trend into your outfit."
    tool_msgs = [m for m in llm.sent[-1] if m["role"] == "tool"]
    assert len(tool_msgs) == 2 and tool_msgs[0]["tool_name"] == "link"


def test_falls_back_to_text_when_the_backend_refuses_tools(monkeypatch):
    monkeypatch.setattr(ReActAgent, "_native_broken", False)

    class Old(_ToolLLM):
        def chat(self, messages, **kw):
            return "Final: plain answer."

    res = ReActAgent(Old([], fail=True)).run("hello")
    assert res.answer == "plain answer." and ReActAgent._native_broken


def test_history_profile_and_language_reach_the_model(monkeypatch):
    monkeypatch.setattr(ReActAgent, "_native_broken", False)
    llm = _ToolLLM([{"content": "Готово."}])
    ReActAgent(llm).run("а подешевле?", history=[{"role": "user", "text": "outfit like Prada"},
                                                 {"role": "ai", "text": "Here it is, 606 €."}],
                        person="sizes: clothes M")
    sent = llm.sent[0]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert "606" in sent[2]["content"] and "[About the user]" in sent[3]["content"]
    assert "Answer in Russian" in sent[3]["content"]


def test_stop_ends_the_run():
    agent = ReActAgent(_StubLLM(["Action: kg[Dior]"] * 5), kg=_FakeKG(), max_steps=5)
    agent.stop()
    assert agent.run("?").answer == "Stopped."


def test_stream_sends_actions_cards_and_a_final(monkeypatch):
    import json

    import pytest
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from fg.api import app as api
    monkeypatch.setattr(ReActAgent, "_native_broken", False)
    llm = _ToolLLM([_call("note", on="#1", text="oversized hoodie"), {"content": "Noted it on the board."}])
    monkeypatch.setattr(api, "_make_agent", lambda body, **hooks: ReActAgent(llm, **hooks))
    monkeypatch.setattr(api, "_learns", lambda body: False)
    c = TestClient(api.create_app())
    with c.stream("POST", "/agent/stream", json={"message": "note it", "run_id": "r1",
                                                  "board": [{"ref": "1", "kind": "moodboard", "text": "soft armour"}],
                                                  "history": [{"role": "user", "text": "hi"}]}) as r:
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start" and events[0]["run_id"] == "r1"
    assert {"do": "note", "on": "1", "text": "oversized hoodie"} in [e.get("action") for e in events]
    assert events[-1]["type"] == "final" and events[-1]["answer"] == "Noted it on the board."
    assert [m["role"] for m in llm.sent[0]][:3] == ["system", "user", "user"]


def test_agent_reads_the_canvas_through_the_director(monkeypatch):
    monkeypatch.setattr(ReActAgent, "_native_broken", False)
    visits = []

    class Canvas:
        def look(self, ref):
            return f"#{ref}: a black coat"

        def review(self, ref, ask=""):
            return f"#{ref}: 7/10"

    llm = _ToolLLM([_call("look", on="#2"), _call("review", on="2"), {"content": "7/10, swap the shoes."}])
    agent = ReActAgent(llm, on_visit=lambda r, t: visits.append((r, t)))
    agent.canvas = Canvas()
    res = agent.run("rate my outfit", board="#2 (outfit) x")
    tool_msgs = [m["content"] for m in llm.sent[-1] if m["role"] == "tool"]
    assert tool_msgs == ["#2: a black coat", "#2: 7/10"] and res.answer.startswith("7/10")
