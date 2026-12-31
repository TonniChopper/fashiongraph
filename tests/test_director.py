"""The router's rules, the critique and the director's skills, with scripted models (no network, no GPU)."""
import json

import pytest

from fg.brain import intent
from fg.brain.critique import critique
from fg.brain.director import Director, _houses


@pytest.mark.parametrize("text, skill", [
    ("rate the single outfit on canvas", "critique"),
    ("what would you change about my outfit?", "critique"),
    ("оцени мой аутфит и скажи что улучшить", "critique"),
    ("как тебе этот образ?", "critique"),
    ("Style this moodboard make it appeal and also find some related information to it", "style_board"),
    ("стилизуй мой мудборд", "style_board"),
    ("Add pictures that fit my moodboard", "board_pictures"),
    ("make my moodboard beautiful", "compose_board"),
    ("разложи мудборд красиво", "compose_board"),
    ("what should I wear to a gallery opening?", "styling"),
    ("как носить кожаную куртку", "styling"),
    ("добавь картинки к мудборду", "board_pictures"),
    ("what's trending in streetwear?", "trend"),
    ("какие сейчас тренды", "trend"),
    ("Link the trend to my outfit", None),            # several canvas actions: the agent
    ("I want to create my own brand", "brand"),
    ("who founded Prada?", None),
])
def test_rules(text, skill):
    assert intent.classify(text) == skill


def test_target_prefers_explicit_then_selected_then_newest():
    board = [{"ref": "1", "kind": "moodboard"}, {"ref": "2", "kind": "outfit"}, {"ref": "3", "kind": "outfit", "selected": True},
             {"ref": "4", "kind": "outfit"}]
    assert intent.target("critique", "rate #2", board) == "2"
    assert intent.target("critique", "rate it", board) == "3"
    assert intent.target("critique", "rate it", [b | {"selected": False} for b in board]) == "4"
    assert intent.target("style_board", "style it", board) == "1"
    assert intent.target("style_board", "style it", board[1:]) is None


class LLM:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def chat(self, messages, **kw):
        self.sent.append(messages)
        return self.replies.pop(0) if self.replies else "chat"


CRIT = json.dumps({"score": 7, "verdict": "Sharp, but the shoes fight the coat.", "works": ["black on black", "long lines"],
                   "improve": [{"slot": "shoes", "change": "black leather derby shoes", "why": "quieter"},
                               {"slot": "accessory", "change": "a slim silver ring", "why": "a glint"}],
                   "occasion": "gallery opening"})


def test_critique_turns_improvements_into_actions():
    vlm = LLM(CRIT)
    card = critique({"ref": "2", "kind": "outfit", "text": 'outfit "From your moodboard", 760 €: Outerwear Julius'},
                    [b"img"], vlm=vlm, llm=LLM(), person="sizes: clothes M", lang="Russian", facts=["over budget"])
    assert card["type"] == "critique" and card["score"] == 7 and card["seen"]
    assert card["improve"][0]["action"] == {"do": "swap", "on": "2", "slot": "shoes", "query": "black leather derby shoes"}
    assert card["improve"][1]["action"]["do"] == "refine"
    sent = vlm.sent[0]
    assert sent[1].images and "Russian" in sent[0].content and "over budget" in sent[1].content


def test_critique_without_pictures_uses_the_text_model():
    text = LLM(CRIT)
    card = critique({"ref": "5", "kind": "look", "text": "runway look: Prada — Fall 2019"}, [], vlm=LLM("never"), llm=text)
    assert not card["seen"] and card["improve"][0]["action"]["do"] == "dress"


class Reader:
    def words(self, srcs, shopper=None, k=6):
        return ["avant-garde", "all black", "draped"] if srcs else []


def _run(director, message, board, **kw):
    events = []
    director._emit = lambda kind, **d: events.append((kind, d))
    res = director.run(message, board=board, **kw)
    return res, events


BOARD = [{"ref": "1", "kind": "moodboard", "text": 'moodboard "untitled" with runway look: Yohji Yamamoto — Fall 2019; '
          'runway look: Yohji Yamamoto — Spring 2020; runway look: Comme des Garçons — Fall 2018', "images": ["/uploads/a.jpg"]},
         {"ref": "2", "kind": "outfit", "text": 'outfit "From your moodboard", 760 €', "images": [], "total": 760, "size_off": 1}]


def test_style_board_reads_the_pictures_and_works_on_the_board():
    direction = json.dumps({"name": "Monastic Drape", "summary": "Black volumes.", "mood": ["avant-garde", "draped", "all black"],
                            "palette": [{"name": "ink", "hex": "#111111"}], "pieces": [{"slot": "outer", "item": "long wool coat"}],
                            "moves": ["layer lengths"], "add": ["black wool texture", "japanese temple"], "houses": []})
    llm = LLM(direction)
    d = Director(llm, reader=Reader())
    res, events = _run(d, "Style this moodboard", BOARD)
    kinds = [k for k, _ in events]
    assert kinds[0] == "visit" and events[0][1]["target"] == "1"
    card = next(e["card"] for k, e in events if k == "card")
    assert card["type"] == "direction" and card["name"] == "Monastic Drape" and card["houses"][0] == "Yohji Yamamoto"
    actions = [e["action"] for k, e in events if k == "action"]
    assert [a["do"] for a in actions] == ["note", "pin", "compose"]
    assert actions[2]["title"] == "Monastic Drape"
    assert "avant-garde, all black, draped" in llm.sent[0][1].content
    assert res.answer.startswith("Done") and res.cards and res.actions


def test_style_board_leans_an_outfit_the_board_already_feeds():
    llm = LLM(json.dumps({"name": "X", "mood": ["dark"], "add": []}))
    board = [BOARD[0] | {"feeds": ["2"]}, BOARD[1]]
    _, events = _run(Director(llm, reader=Reader()), "style my moodboard", board)
    assert [e["action"]["do"] for k, e in events if k == "action"] == ["note", "compose", "refine"]


def test_critique_skill_on_the_newest_outfit_with_facts(monkeypatch):
    monkeypatch.setattr("fg.brain.pictures.load", lambda s, shopper=None: b"x")
    vlm, llm = LLM(CRIT), LLM()
    d = Director(llm, vlm=lambda: vlm)
    board = [BOARD[0], BOARD[1] | {"images": ["https://shop/a.jpg", "https://shop/b.jpg"]}]
    res, events = _run(d, "rate the single outfit on canvas", board, budget=600)
    card = next(e["card"] for k, e in events if k == "card")
    assert card["target"] == "2" and "over the usual budget" in card["facts"][0] and "not in the person's size" in card["facts"][1]
    assert res.answer.startswith("7/10") and card["seen"] and vlm.sent[0][1].images


def test_board_pictures_and_an_empty_board():
    res, events = _run(Director(LLM(), reader=Reader()), "add pictures that fit my moodboard", BOARD)
    assert [e["action"] for k, e in events if k == "action"] == [{"do": "pin", "on": "1", "q": "avant-garde all black draped", "n": 3}]
    _, events = _run(Director(LLM(), reader=Reader()), "add pictures of sea fog to my moodboard", BOARD)
    assert [e["action"]["q"] for k, e in events if k == "action"] == ["sea fog"]
    res, _ = _run(Director(LLM()), "rate my outfit", [])
    assert "nothing on the board" in res.answer


def test_unknown_requests_ask_the_model_then_go_to_the_agent():
    seen = {}

    class Agent:
        canvas = None

        def run(self, message, **kw):
            seen.update(kw, message=message)
            from fg.brain.agent import AgentResult
            return AgentResult("agent answer")

        def stop(self):
            pass

    d = Director(LLM("chat"), make_agent=lambda **hooks: Agent())
    res, _ = _run(d, "how do these work together?", BOARD)
    assert res.answer == "agent answer" and "#1 (moodboard)" in seen["board"]
    d = Director(LLM("critique", CRIT), vlm=lambda: None)
    res, events = _run(d, "how do these work together?", BOARD)
    assert any(k == "card" and e["card"]["type"] == "critique" for k, e in events)


def test_houses_on_a_board():
    assert _houses(BOARD[0]["text"]) == ["Yohji Yamamoto", "Comme des Garçons"]


def test_compose_board_names_the_board_and_picks_a_paper():
    llm = LLM('{"title": "Black Silence", "paper": "bone"}')
    res, events = _run(Director(llm, reader=Reader()), "make my moodboard beautiful", BOARD)
    assert [e["action"] for k, e in events if k == "action"] == [{"do": "compose", "on": "1", "title": "Black Silence", "paper": "bone"}]
    assert "avant-garde" in llm.sent[0][1].content and "Undo" in res.answer


def test_styling_is_its_own_request_and_follows_the_words():
    llm = LLM(json.dumps({"title": "Gallery opening", "outfits": [{"name": "Ink", "pieces": [{"slot": "top", "item": "black knit"}]}]}))
    res, events = _run(Director(llm), "what should I wear to a gallery opening?", BOARD)
    card = next(e["card"] for k, e in events if k == "card")
    assert card["type"] == "style" and card["title"] == "Gallery opening"
    assert "gallery opening" in llm.sent[0][1].content and res.answer.startswith("1 look: Ink")


def test_freedom_decides_whether_the_agent_adds_a_touch():
    runs = []

    class Agent:
        canvas = None

        def __init__(self, **hooks):
            self.hooks = hooks

        def run(self, message, **kw):
            runs.append((message, self.hooks))
            from fg.brain.agent import AgentResult
            return AgentResult("A grounding capsule in undyed wool, for the same mood.")

        def stop(self):
            pass

    styling = json.dumps({"title": "Gallery", "outfits": [{"name": "Ink", "pieces": []}]})
    ask = "what should I wear to a gallery opening?"
    res, _ = _run(Director(LLM(styling), make_agent=lambda **h: Agent(**h)), ask, BOARD, freedom="strict")
    assert not runs and "✦" not in res.answer
    res, _ = _run(Director(LLM(styling), make_agent=lambda **h: Agent(**h)), ask, BOARD, freedom="balanced")
    assert "✦ A grounding capsule" in res.answer
    message, hooks = runs[0]
    assert hooks["max_steps"] == 2 and hooks["temperature"] == 0.45 and "gallery opening" in message
    runs.clear()
    _run(Director(LLM(CRIT), vlm=lambda: None, make_agent=lambda **h: Agent(**h)), "rate my outfit", BOARD, freedom="balanced")
    assert not runs                                     # a critique stays a critique unless the stylist is free
    _run(Director(LLM(CRIT), vlm=lambda: None, make_agent=lambda **h: Agent(**h)), "rate my outfit", BOARD, freedom="free")
    assert runs and runs[0][1]["temperature"] == 0.8


def test_a_flourish_with_nothing_to_add_stays_silent():
    class Agent:
        canvas = None

        def run(self, message, **kw):
            from fg.brain.agent import AgentResult
            return AgentResult("nothing to add")

        def stop(self):
            pass

    styling = json.dumps({"title": "Gallery", "outfits": [{"name": "Ink", "pieces": []}]})
    res, _ = _run(Director(LLM(styling), make_agent=lambda **h: Agent()), "what should I wear to a gallery opening?", BOARD)
    assert "✦" not in res.answer


class Shop:
    """The runway archive as the director sees it."""
    archive = object()

    def __init__(self):
        self.asked = []

    def find_house(self, text):
        return "alexander mcqueen" if "mcqueen" in text.lower() else None

    def archive_looks(self, house, years, words, n=6, **kw):
        self.asked.append((house, years, words))
        return [{"kind": "look", "look": i, "title": f"Alexander McQueen — Fall {1996 + i * 2} Ready-to-Wear", "image": f"/shop/runway/{i}.jpg"} for i in range(n)]

    def library(self, text, gender=None, n=3):
        return []


def test_make_board_plans_gathers_checks_and_lays_out(monkeypatch):
    plan = json.dumps({"title": "Savage Beauty", "house": "Alexander McQueen", "years": [1995, 2010], "runway": "tartan feathers lace",
                       "associations": ["highland moor in fog", "victorian mourning jewellery"], "words": ["Highland Rape", "bone and lace"],
                       "palette": ["#1a1a1a", "#7a1f2b", "bad"], "paper": "bone"})
    web = {"highland moor in fog": [{"kind": "image", "src": f"/image?url=m{i}", "thumb": f"/image?url=m{i}", "title": f"moor {i}"} for i in range(5)],
           "victorian mourning jewellery": [{"kind": "image", "src": f"/image?url=j{i}", "thumb": f"/image?url=j{i}", "title": f"jet {i}"} for i in range(5)]}
    monkeypatch.setattr("fg.tools.images.search_web", lambda q, n=8: web[q])

    class Rank(Reader):
        def rank(self, srcs, text, shopper=None):         # the first two of each search fit, a sneaker ad would not
            return [0.3 if s[-1] in "01" else 0.05 for s in srcs]

    shop = Shop()
    d = Director(LLM(plan), shopper=shop, reader=Rank())
    res, events = _run(d, "create a moodboard inspired by archival McQueen when Alexander was alive", [])
    assert shop.asked == [("alexander mcqueen", [1995, 2010], "tartan feathers lace")]
    board = next(e["action"] for k, e in events if k == "action")
    assert board["do"] == "board" and board["title"] == "Savage Beauty" and board["paper"] == "bone"
    kinds = [p["kind"] for p in board["pictures"]]
    assert kinds[:6] == ["look"] * 6 and kinds.count("image") == 4
    assert {p["title"] for p in board["pictures"] if p["kind"] == "image"} == {"moor 0", "moor 1", "jet 0", "jet 1"}
    assert board["palette"] == ["#1a1a1a", "#7a1f2b"] and board["words"] == ["Highland Rape", "bone and lace"]
    assert "6 runway looks from Alexander Mcqueen, 1995–2010" in res.answer and "left out" in res.answer


def test_the_agent_pins_only_what_fits_and_hears_what_it_pinned(monkeypatch):
    monkeypatch.setattr(ReActAgent, "_native_broken", False) if False else None
    from fg.brain.agent import ReActAgent as Agent
    actions = []

    class Canvas:
        def pick_pictures(self, queries, brief, per=2):
            return [{"kind": "image", "src": "/image?url=x", "title": "a moor in fog"}] if "moor" in queries[0] else []

    agent = Agent(LLM("Action: pin[#1 | highland moor]", "Action: pin[#1 | sneakers]", "Final: done"), on_action=actions.append)
    agent.canvas = Canvas()
    res = agent.run("add a moor", board="#1 (moodboard) x")
    assert len(actions) == 1 and actions[0]["pictures"][0]["title"] == "a moor in fog"
    assert "Pinned on #1: a moor in fog" in res.trace[0] and "nothing was pinned" in res.trace[1]


def test_the_stylist_checks_its_own_board_and_fixes_it_once(monkeypatch):
    monkeypatch.setattr("fg.brain.pictures.contact_sheet", lambda srcs, shopper=None, read=None: (read.extend(range(len(srcs))) if read is not None else None) or b"sheet")
    vlm = LLM('{"score": 6, "off": [3], "missing": "victorian jet brooch", "why": "an advert"}')
    d = Director(LLM(), vlm=lambda: vlm)
    added = [{"kind": "image", "src": "/image?url=jet", "title": "jet"}]
    monkeypatch.setattr(d, "pick_pictures", lambda queries, brief, per=2: added if queries == ["victorian jet brooch"] else [])
    pics = [{"kind": "look", "title": "a"}, {"kind": "look", "title": "b"}, {"kind": "image", "title": "sneaker ad"}, {"kind": "image", "title": "moor"}]
    kept, said = d.review_board("archival McQueen", pics)
    assert [p["title"] for p in kept] == ["a", "b", "moor", "jet"]
    assert "dropped 1" in said and "added 1 of victorian jet brooch" in said
    assert vlm.sent[0][0].images == [__import__("base64").b64encode(b"sheet").decode()]


def test_a_review_that_dislikes_everything_keeps_the_archive():
    import fg.brain.pictures as pictures
    vlm = LLM('{"off": [1, 2, 3, 4], "missing": ""}')
    d = Director(LLM(), vlm=lambda: vlm)
    orig = pictures.contact_sheet
    pictures.contact_sheet = lambda srcs, shopper=None, read=None: (read.extend(range(len(srcs))) if read is not None else None) or b"sheet"
    try:
        kept, _ = d.review_board("x", [{"kind": "look", "title": "a"}, {"kind": "look", "title": "b"}, {"kind": "image", "title": "c"}, {"kind": "image", "title": "d"}])
    finally:
        pictures.contact_sheet = orig
    assert [p["title"] for p in kept] == ["a", "b"]


def test_thinking_is_stripped_from_answers():
    from fg.llm.ollama_backend import _no_thinking
    assert _no_thinking("<think>hmm</think>\nFinal: yes") == "Final: yes"
    assert _no_thinking('half a thought</think> {"a": 1}') == '{"a": 1}'


def test_ollama_is_asked_not_to_think_and_retried_without_the_switch(monkeypatch):
    import requests
    from fg.llm.ollama_backend import OllamaLLM
    from fg.llm.base import Message
    sent = []

    class R:
        def __init__(self, code, body): self.status_code, self._b, self.text = code, body, str(body)
        def json(self): return self._b
        def raise_for_status(self): pass

    def post(url, json, timeout):
        sent.append(dict(json))
        return R(400, {"error": 'model does not support "think"'}) if "think" in json else R(200, {"message": {"content": "ok"}})
    monkeypatch.setattr(requests, "post", post)
    llm = OllamaLLM(model="m")
    assert llm.chat([Message(role="user", content="hi")]) == "ok"
    assert sent[0]["think"] is False and "think" not in sent[1] and sent[1]["keep_alive"]
    llm.chat([Message(role="user", content="again")])
    assert "think" not in sent[2]                          # remembered


def test_an_answer_lost_in_thinking_says_so(monkeypatch):
    import requests, pytest
    from fg.llm.ollama_backend import OllamaLLM
    from fg.llm.base import LLMError, Message

    class R:
        status_code, text = 200, ""
        def json(self): return {"message": {"content": "", "thinking": "long thoughts"}}
        def raise_for_status(self): pass
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: R())
    with pytest.raises(LLMError, match="thinking"):
        OllamaLLM(model="m").chat([Message(role="user", content="hi")])


def test_a_watched_answer_is_streamed_with_progress_and_can_be_stopped(monkeypatch):
    import json as _json
    import requests, pytest
    from fg.llm import ollama_backend as ob
    from fg.llm.base import LLMError, Message
    chunks = [{"message": {"content": "Hel"}}, {"message": {"content": "lo"}},
              {"message": {"content": ""}, "done": True, "eval_count": 2, "eval_duration": 10**9}]

    class R:
        status_code, text = 200, ""
        closed = False
        def raise_for_status(self): pass
        def iter_lines(self): return (_json.dumps(c).encode() for c in chunks)
        def close(self): R.closed = True
    sent = []
    monkeypatch.setattr(requests, "post", lambda url, json, timeout, stream=False: sent.append((json["stream"], stream)) or R())
    seen = []
    ob.watch(lambda n, s: seen.append(n))
    try:
        assert ob.OllamaLLM(model="m").chat([Message(role="user", content="hi")]) == "Hello"
        assert sent[0] == (True, True) and seen == [1, 2, 3] and R.closed
        ob.watch(lambda n, s: n < 2)
        with pytest.raises(LLMError, match="Stopped"):
            ob.OllamaLLM(model="m").chat([Message(role="user", content="hi")])
    finally:
        ob.watch(None)


def test_shows_are_named_any_usual_way():
    from fg.shop.stylist import _show_key
    assert _show_key("Autumn/Winter 1996") == _show_key("fall 1996 ready to wear") == _show_key("AW96") == ("fall", 1996)
    assert _show_key("SS99") == _show_key("spring 1999 ready to wear") == ("spring", 1999)
    assert _show_key("fall 2005 menswear") != _show_key("fall 2005")


def test_a_cut_off_json_card_keeps_its_whole_parts():
    from fg.brain.cards import _extract_json
    raw = '{"title": "T", "outfits": [{"name": "A", "why": "w, x"}, {"name": "B", "pie'
    assert _extract_json(raw) == {"title": "T", "outfits": [{"name": "A", "why": "w, x"}]}


def test_a_brief_without_the_word_moodboard_still_makes_one():
    from fg.brain.intent import classify
    assert classify("inspired by archival mcQueen when Alexander was alive") == "make_board"
    assert classify("в духе раннего Margiela") == "make_board"
    assert classify("what should I wear inspired by Prada") == "styling"


def test_a_picture_that_does_not_open_leaves_the_board(monkeypatch):
    monkeypatch.setattr("fg.brain.pictures.contact_sheet", lambda srcs, shopper=None, read=None: read.extend([0, 1, 3]) or b"sheet")
    d = Director(LLM(), vlm=lambda: LLM('{"off": [], "missing": ""}'))
    pics = [{"kind": "look", "title": "a"}, {"kind": "image", "title": "b"}, {"kind": "image", "title": "broken"}, {"kind": "image", "title": "d"}]
    kept, said = d.review_board("x", pics)
    assert [p["title"] for p in kept] == ["a", "b", "d"] and "dropped 1" in said


def test_pictures_already_on_the_canvas_are_not_brought_again(monkeypatch):
    web = [{"kind": "image", "src": f"/image?url=p{i}", "thumb": f"/image?url=p{i}", "title": f"p{i}"} for i in range(4)]
    monkeypatch.setattr("fg.tools.images.search_web", lambda q, n=8: web)
    d = Director(LLM())
    d.seen = {"/image?url=p0", "/image?url=p1"}
    assert [p["title"] for p in d.pick_pictures(["q"], "brief", per=2)] == ["p2", "p3"]
