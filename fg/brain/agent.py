"""Autonomous ReAct agent — decides *when* to reach for a tool.

The static KG/RAG answer what the system already knows; this agent lets the LLM
choose, mid-reasoning, to look something up — the knowledge graph for relational
facts, or the live web for anything current/unknown — then answer with citations.

Two ways to call tools: the backend's own tool calling where it has one (Ollama's
``tools``: arguments come back as structured JSON, which small local models get right
far more often), and a text ReAct loop (Thought → Action → Observation → …) that works
on any backend. A run starts native and falls back to text if the backend refuses.
Bounded by ``max_steps``, and stoppable from outside (:meth:`ReActAgent.stop`).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from fg.llm.base import LLM, Message

logger: logging.Logger = logging.getLogger(__name__)

#: Tools that look things up or make a card.
_LOOKUP_TOOLS = {"search", "kg", "style", "brand", "trend", "goes_with", "forecast", "shop"}
#: Tools that work on the canvas itself; the front end carries them out.
_CANVAS_TOOLS = {"link", "note", "pin", "dress", "refit"}
#: Tools that read the canvas (answered by the director that runs the agent).
_READ_TOOLS = {"look", "review"}
_KNOWN_TOOLS = _LOOKUP_TOOLS | _CANVAS_TOOLS | _READ_TOOLS
_REF_RE = re.compile(r"#(\d+)")
_ACTION_RE = re.compile(r"Action:\s*(\w+)\s*\[(.+?)\]", re.IGNORECASE | re.DOTALL)
_FINAL_RE = re.compile(r"Final(?:\s*Answer)?:\s*(.+)", re.IGNORECASE | re.DOTALL)

_INTRO = """You are FashionGraph, an expert fashion stylist who works on the user's canvas.

Decide what the user needs, use the right tool, and keep the canvas tidy: every tool that makes a card puts \
that card on the canvas, so never make the same card twice.

"""

_TEXT_TOOLS = """Tools that find things out (one per Action):

Action: search[<query>]     # live web search: current facts, prices, latest shows, today's trends
Action: kg[<entity>]        # facts and designer lineage from the knowledge graph (houses, designers)
Action: style[<idea>]       # styling ideas as a card: looks with pieces and palettes; free to take an idea somewhere new
Action: brand[<brief>]      # a brand's DNA (aesthetic, values, materials, palette)
Action: trend[<topic>]      # analyse a trend, or rate how plausible one is
Action: goes_with[<pieces the user has>]  # what completes a look (learned from real outfits)
Action: forecast[<product attributes>]    # a new product's sales curve (from real sales data)
Action: shop[<what to buy, in English>]   # REAL garments in stock with price and link: one piece ("black wool coat \
women under 300"), a whole outfit ("minimal gallery outfit men under 600") or a house's look for less ("outfit like \
Prada for 500"). State budget and gender if the user gave them.

Tools that work ON the canvas. Things on the canvas are called #1, #2, ... (see the list in the message):

Action: look[#a]               # look closer at #a: what it is and what its pictures show
Action: review[#a]             # a stylist's critique of #a (outfit, look, picture, moodboard): score, what to improve

Action: link[#a > #b]          # draw a thread: #a feeds #b. A card, note or picture threaded into an outfit steers it.
Action: note[#a | words]       # pin a short note on moodboard #a (or next to #a). Words on a moodboard steer its outfit.
Action: pin[#a | picture search]   # pin two pictures found for the search onto moodboard #a
Action: dress[#a, #b | mood words] # a new outfit from real garments, from what #a, #b show, leaning to the mood words
Action: refit[#a | change in words]  # change outfit #a: "more streetwear", "cheaper", "all black", "no hat", "for men"

Or finish with:

Final: <your answer for the user>

"""

_RULES = """Rules:
- Work one step at a time (Thought, Action, Observation, ...). Chain tools when useful.
- Read the canvas list first. If a card there already answers part of the question (a trend, a lineage), use it: \
do not call that tool again.
- To rate, review or improve something on the canvas, use review[#n]; never a trend card for that.
- When the user talks about the canvas, a moodboard, an outfit, "this" or "these", act on the canvas with \
link / note / pin / dress / refit. To connect a trend with a moodboard: link the trend card to the outfit (or \
dress a new outfit from the moodboard and the trend), and note on the moodboard what the trend brings to it.
- Never invent products, prices or shops: only name what the shop tool returned.
- The Final answer is short: two or three sentences, saying what you did and the one thing the cards do not \
already say. Never repeat what a card shows. No lists of links: the sources are shown for you.

If the user has a canvas selection and asks to change it ("less formal", "darker"), call the SAME tool that made \
that card with the adjusted request, or refit the outfit.
- Answer in the language the user writes in.
- Use what the profile says about the person (sizes, build, budget) when you style or shop for them."""

SYSTEM = _INTRO + _TEXT_TOOLS + _RULES

#: The same instructions for native tool calling: the tools are described by their schemas instead.
NATIVE_SYSTEM = _INTRO + """Things on the canvas are called #1, #2, ... (see the list in the message); the canvas \
tools take those numbers. Call one tool at a time and look at its result before the next one; when you are done, \
reply with your answer as plain text.

""" + _RULES.replace("Work one step at a time (Thought, Action, Observation, ...). ", "")

def _fn(name: str, about: str, **props: tuple[str, str]) -> dict:
    """A tool schema; ``props`` are name -> (type, description), all required."""
    schema = {k: ({"type": "array", "items": {"type": "string"}} if t == "array" else {"type": t}) | {"description": d}
              for k, (t, d) in props.items()}
    return {"type": "function", "function": {"name": name, "description": about,
                                             "parameters": {"type": "object", "properties": schema,
                                                            "required": list(props)}}}

#: Tool schemas for native tool calling (Ollama ``tools``).
TOOL_SPECS: list[dict] = [
    _fn("search", "Live web search: current facts, prices, latest shows, today's trends.", query=("string", "What to search for")),
    _fn("kg", "Facts and designer lineage from the knowledge graph (houses, designers).", entity=("string", "A house, designer or concept")),
    _fn("style", "Styling ideas as a card: two or three looks with pieces, palettes and reasons. Free to riff: take a theme, "
                 "a mood or a word somewhere unexpected but wearable.", request=("string", "The idea to style, in English")),
    _fn("brand", "A brand's DNA: aesthetic, values, materials, palette. Makes a brand card.", brief=("string", "The brand idea")),
    _fn("trend", "Analyse a trend or rate how plausible it is, with evidence. Makes a trend card.", topic=("string", "The trend, in English")),
    _fn("goes_with", "What completes a look, learned from real outfits.", pieces=("string", "The pieces the user has")),
    _fn("forecast", "A new product's sales curve, from real sales data.", product=("string", "Product attributes")),
    _fn("shop", "REAL garments in stock with price and link: one piece, a whole outfit, or a house's look for less. "
                "Give budget and gender if known.", request=("string", "What to buy, in English, e.g. 'minimal gallery outfit women under 600'")),
    _fn("look", "Look closer at a thing on the canvas: what it is and what its pictures show.", on=("string", "Canvas number, e.g. #2")),
    _fn("review", "A stylist's critique of a canvas thing (outfit, look, picture, moodboard): a score, what works, what to improve. "
                  "Use it whenever the user asks to rate, review or improve something.", on=("string", "Canvas number")),
    _fn("link", "Draw a thread on the canvas: 'from' feeds 'to'. A card, note or picture threaded into an outfit steers it.",
        **{"from": ("string", "Canvas number, e.g. #3"), "to": ("string", "Canvas number, e.g. #1")}),
    _fn("note", "Pin a short note on a moodboard (or next to a thing). Words on a moodboard steer its outfit.",
        on=("string", "Canvas number"), text=("string", "The note, a few words")),
    _fn("pin", "Pin two pictures found for a search onto a moodboard.", on=("string", "Canvas number of the moodboard"),
        search=("string", "What the pictures should show")),
    _fn("dress", "A new outfit of real garments from canvas things, leaning to mood words.",
        **{"from": ("array", "Canvas numbers, e.g. ['#1', '#3']"), "mood": ("string", "Mood words, may be empty")}),
    _fn("refit", "Change an outfit on the canvas: 'more streetwear', 'cheaper', 'all black', 'no hat', 'for men'.",
        on=("string", "Canvas number of the outfit"), change=("string", "The change in words")),
]


def _arg_text(name: str, args: dict) -> str:
    """Native tool arguments in the text form the tools take (``#3 > #1``, ``#1 | words``)."""
    ref = lambda v: "#" + str(v).strip().lstrip("#")
    if name == "link":
        return f"{ref(args.get('from', ''))} > {ref(args.get('to', ''))}"
    if name in ("look", "review"):
        return ref(args.get("on", ""))
    if name in ("note", "pin", "refit"):
        words = args.get({"note": "text", "pin": "search", "refit": "change"}[name], "")
        return f"{ref(args.get('on', ''))} | {words}"
    if name == "dress":
        refs = args.get("from") or []
        refs = refs if isinstance(refs, list) else re.findall(r"\d+", str(refs))
        return f"{', '.join(ref(r) for r in refs)} | {args.get('mood', '')}"
    vals = [str(v) for v in args.values() if v not in (None, "")]
    return vals[0] if vals else ""


def language_of(text: str) -> str:
    """The language to answer in, as far as a cheap look can tell (the model handles the rest)."""
    if re.search(r"[а-яё]", text, re.I):
        return "Russian" if not re.search(r"[іїєґ]", text, re.I) else "Ukrainian"
    if re.search(r"[äöüß]", text, re.I):
        return "German"
    return "English"


class _NoNativeTools(Exception):
    """The backend cannot do native tool calling; the text loop takes over."""


@dataclass
class AgentResult:
    """Outcome of an agent run."""
    answer: str
    sources: list[str] = field(default_factory=list)
    steps: int = 0
    trace: list[str] = field(default_factory=list)
    learned: dict = field(default_factory=dict)
    cards: list[dict] = field(default_factory=list)   # typed artifacts for the canvas
    actions: list[dict] = field(default_factory=list)  # canvas actions for the front end to carry out


class ReActAgent:
    """LLM + tools (web search, knowledge graph) in a bounded reasoning loop.

    Attributes:
        llm: The language model.
        kg: Optional ``KnowledgeGraph`` for the ``kg`` tool.
        max_steps: Hard cap on tool-use iterations.
    """

    def __init__(
        self,
        llm: LLM,
        *,
        kg: Any | None = None,
        indexer: Any | None = None,
        context_builder: Any | None = None,
        compat: Any | None = None,
        forecaster: Any | None = None,
        shopper: Any | None = None,
        max_steps: int = 4,
        k: int = 4,
        temperature: float = 0.2,
        on_step: Callable[[str], None] | None = None,
        on_card: Callable[[dict], None] | None = None,
        on_action: Callable[[dict], None] | None = None,
        on_visit: Callable[[str | None, str], None] | None = None,
    ) -> None:
        """Initializes the agent.

        Args:
            llm: LLM backend.
            kg: Optional knowledge graph (enables the ``kg`` tool + ingestion).
            indexer: Optional RAG indexer (enables passage ingestion).
            context_builder: Optional ``ContextBuilder`` — grounds the style/brand/
                trend capability tools in KG + RAG.
            shopper: Optional ``fg.shop`` ``Shopper`` — enables the ``shop`` tool and
                adds what the shops say about a house to its lineage card.
            max_steps: Max tool iterations before forcing a final answer.
            k: Web-search results per ``search`` call.
            on_step: Optional callback for live step logging.
            on_card: Optional callback for each card as it is made.
            on_action: Optional callback for each canvas action (link, note, pin, dress, refit).
        """
        self.llm = llm
        self.kg = kg
        self.indexer = indexer
        self.context_builder = context_builder
        self.compat = compat
        self.forecaster = forecaster
        self.shopper = shopper
        self.max_steps = max_steps
        self.k = k
        self.temperature = temperature        # how freely it chooses: low keeps to the obvious, higher takes ideas further
        self.on_step = on_step
        self.on_card = on_card
        self.on_action = on_action
        self.on_visit = on_visit              # the stylist goes to a canvas thing (the front end moves its cursor there)
        self.canvas: Any | None = None        # the director: answers look / review
        self._stop = threading.Event()        # set from outside to end the run after the current step
        self._lang = "English"
        self._person = ""
        self._collected: list[dict] = []      # web results seen this run (for ingestion)
        self._cards: list[dict] = []          # typed cards produced this run
        self._actions: list[dict] = []        # canvas actions this run
        self._done: dict[tuple[str, str], str] = {}   # (tool, arg) -> observation, so nothing runs twice
        self._refs: set[str] = set()          # the #numbers on the canvas

    def stop(self) -> None:
        """Ends the run after the step in progress (the user pressed Stop, or left)."""
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def run(self, question: str, context: str = "", board: str = "", *,
            history: list[dict] | None = None, person: str = "") -> AgentResult:
        """Answers *question*, using tools as needed.

        Args:
            question: The user's request.
            context: Optional referent context — e.g. the canvas object(s) the user
                selected, so "review this" / "make it less formal" bind to a
                specific thing rather than being ambiguous ("which *this*?").
            board: Optional list of what is on the canvas, one ``#n (kind) ...`` line each;
                the canvas tools refer to these numbers.
            history: The last turns, ``[{"role": "user"|"assistant", "text": ...}]``, oldest first,
                so "cheaper" or "and for men?" mean something.
            person: What the profile says about the user (sizes, build, budget), in one line.

        Returns:
            An :class:`AgentResult` with answer, cited sources, and a trace.
        """
        self._lang = language_of(question)
        self._person = person.strip()
        parts = []
        if self._person:
            parts.append(f"[About the user]\n{self._person}")
        if board.strip():
            parts.append(f"[On the canvas]\n{board.strip()}")
        if context.strip():
            parts.append(f"[Canvas selection — the user is referring to this]\n{context.strip()}")
        if self._lang != "English":
            parts.append(f"[Answer in {self._lang}.]")
        user = "\n\n".join([*parts, question]) if parts else question
        past = [(("assistant" if h.get("role") in ("ai", "assistant") else "user"), str(h.get("text", ""))[:700])
                for h in (history or [])[-6:] if str(h.get("text", "")).strip()]
        sources: list[str] = []
        trace: list[str] = []
        self._collected = []
        self._cards = []
        self._actions = []
        self._done = {}
        self._refs = set(_REF_RE.findall(board))
        self._seen_urls: set[str] = set()

        if self._native():
            try:
                return self._run_native(past, user, sources, trace)
            except _NoNativeTools as exc:
                logger.info("native tool calling unavailable (%s); using the text loop", exc)
                type(self)._native_broken = True
        return self._run_text(past, user, sources, trace)

    # ---- the two loops ------------------------------------------------

    #: Set once a backend has refused native tool calling, so later runs do not try again.
    _native_broken = False

    def _native(self) -> bool:
        from fg.config import settings
        mode = getattr(settings, "agent_tools", "auto")
        return (mode != "text" and hasattr(self.llm, "chat_tools")
                and not (mode == "auto" and type(self)._native_broken))

    def _run_native(self, past: list[tuple[str, str]], user: str, sources: list[str], trace: list[str]) -> AgentResult:
        msgs: list[dict] = [{"role": "system", "content": NATIVE_SYSTEM},
                            *({"role": r, "content": t} for r, t in past), {"role": "user", "content": user}]
        for step in range(self.max_steps):
            if self.stopped:
                return self._result("Stopped.", sources, step, trace)
            try:
                reply = self.llm.chat_tools(msgs, TOOL_SPECS, temperature=self.temperature, max_tokens=500)
            except Exception as exc:  # noqa: BLE001 — an old server or a model without tools
                if step == 0 and not trace:
                    raise _NoNativeTools(str(exc)) from exc
                raise
            content = (reply.get("content") or "").strip()
            calls = reply.get("tool_calls") or []
            if not calls:                                  # some models still write the text form
                action = _ACTION_RE.search(content)
                if action and action.group(1).lower() in _KNOWN_TOOLS:
                    calls = [{"function": {"name": action.group(1).lower(), "arguments": {"_": action.group(2).strip()}}}]
                else:
                    final = _FINAL_RE.search(content)
                    return self._result(final.group(1).strip() if final else content, sources, step + 1, trace)
            msgs.append({"role": "assistant", "content": content, "tool_calls": calls})
            for call in calls[:3]:
                fn = call.get("function") or {}
                name, args = str(fn.get("name", "")).lower(), fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {"_": args}
                arg = args["_"] if "_" in args else _arg_text(name, args)
                obs = self._run_tool(name, arg, sources) if name in _KNOWN_TOOLS else f"There is no tool {name!r}."
                self._log(trace, name, arg, obs)
                msgs.append({"role": "tool", "content": obs, "tool_name": name})
        if self.stopped:
            return self._result("Stopped.", sources, self.max_steps, trace)
        msgs.append({"role": "user", "content": "Give your answer now, using what you found. Do not call tools."})
        reply = self.llm.chat_tools(msgs, [], temperature=self.temperature, max_tokens=600)
        return self._result((reply.get("content") or "").strip(), sources, self.max_steps, trace)

    def _run_text(self, past: list[tuple[str, str]], user: str, sources: list[str], trace: list[str]) -> AgentResult:
        messages: list[Message] = [Message("system", SYSTEM), *(Message(r, t) for r, t in past), Message("user", user)]
        for step in range(self.max_steps):
            if self.stopped:
                return self._result("Stopped.", sources, step, trace)
            raw = self.llm.chat(messages, temperature=self.temperature, max_tokens=500)
            final = _FINAL_RE.search(raw)
            action = _ACTION_RE.search(raw)
            known = action and action.group(1).lower() in _KNOWN_TOOLS
            # Prefer a known tool action if one appears before the (maybe hallucinated) Final.
            if known and (not final or action.start() < final.start()):
                tool, arg = action.group(1).lower(), action.group(2).strip()
                obs = self._run_tool(tool, arg, sources)
                self._log(trace, tool, arg, obs)
                messages.append(Message("assistant", raw.strip()))
                messages.append(Message("user", f"Observation: {obs}"))
                continue
            if final:
                return self._result(final.group(1).strip(), sources, step + 1, trace)
            # No parsable action or final → treat the whole reply as the answer.
            return self._result(raw.strip(), sources, step + 1, trace)

        if self.stopped:
            return self._result("Stopped.", sources, self.max_steps, trace)
        # Out of steps — force a final answer from what we've gathered.
        messages.append(Message("user", "Give your Final answer now, using what you found."))
        raw = self.llm.chat(messages, temperature=self.temperature, max_tokens=600)
        answer = (_FINAL_RE.search(raw).group(1).strip()
                  if _FINAL_RE.search(raw) else raw.strip())
        return self._result(answer, sources, self.max_steps, trace)

    def _log(self, trace: list[str], tool: str, arg: str, obs: str) -> None:
        trace.append(f"{tool}[{arg}] → {obs[:100]}")
        if self.on_step:
            self.on_step(f"· {tool}[{arg[:50]}]")

    def _result(self, answer: str, sources: list[str], steps: int, trace: list[str]) -> AgentResult:
        return AgentResult(_tidy(answer), list(dict.fromkeys(sources)), steps, trace,
                           cards=list(self._cards), actions=list(self._actions))

    # ---- tools --------------------------------------------------------

    #: capability tool → card builder in fg.brain.cards
    _CARD_BUILDERS = {"style": "build_style_card", "brand": "build_brand_card",
                      "trend": "build_trend_card"}

    def _run_tool(self, tool: str, arg: str, sources: list[str]) -> str:
        """Executes a tool once per run (a repeat gets the earlier observation back), returns an observation."""
        key = (tool, re.sub(r"\s+", " ", arg.lower()).strip(" .\"'"))
        if key in self._done:
            return f"Already done, here it is again (do not repeat it): {self._done[key][:600]}"
        obs = self._dispatch(tool, arg, sources)
        self._done[key] = obs
        return obs

    def _dispatch(self, tool: str, arg: str, sources: list[str]) -> str:
        if tool in _CANVAS_TOOLS:
            return self._canvas(tool, arg)
        if tool in _READ_TOOLS:
            refs = _REF_RE.findall(arg) or re.findall(r"\d+", arg)
            if not refs:
                return f"Name the canvas thing: {tool}[#1]."
            if self.canvas is None:
                return "The canvas cannot be read here."
            return self.canvas.look(refs[0]) if tool == "look" else self.canvas.review(refs[0])
        if tool == "search":
            return self._tool_search(arg, sources)
        if tool == "kg":
            return self._tool_kg(arg)
        if tool == "goes_with":
            return self._tool_goes_with(arg)
        if tool == "forecast":
            return self._tool_forecast(arg)
        if tool == "shop":
            return self._tool_shop(arg)
        if tool in self._CARD_BUILDERS:
            return self._capability(tool, arg)
        return f"Unknown tool {tool!r}."

    def _emit(self, card: dict) -> dict:
        """Puts a card on the canvas. A second card of the same kind in one run (a trend analysed twice, a
        lineage looked up again) replaces the first instead of piling up next to it."""
        same = next((c for c in self._cards if c.get("type") == card.get("type")
                     and card.get("type") not in ("shop", "outfit")), None)
        card["id"] = same["id"] if same else f"c{uuid.uuid4().hex[:10]}"
        if same:
            self._cards[self._cards.index(same)] = card
        else:
            self._cards.append(card)
        if self.on_card:
            self.on_card(card)
        return card

    def _canvas(self, tool: str, arg: str) -> str:
        """A canvas action: checked here, carried out by the front end. Returns what the model should know."""
        head, _, words = arg.partition("|")
        refs = _REF_RE.findall(head if words else arg)
        words = words.strip() if words else ""
        if not refs:
            return f"Name what to act on with its number from the canvas list, e.g. {tool}[#1 | ...]."
        missing = [r for r in refs if self._refs and r not in self._refs]
        if missing:
            return f"There is no #{missing[0]} on the canvas. Use the numbers from the list."
        if tool == "link":
            if len(refs) < 2:
                return "link needs two things: link[#a > #b]."
            action = {"do": "link", "a": refs[0], "b": refs[1]}
            obs = f"Threaded #{refs[0]} into #{refs[1]}. If #{refs[1]} is an outfit, it is fitted again from it."
        elif tool == "note":
            if not words:
                return "note needs words: note[#a | words]."
            action = {"do": "note", "on": refs[0], "text": words[:160]}
            obs = f"Pinned the note on #{refs[0]}."
        elif tool == "pin":
            if not words:
                return "pin needs a picture search: pin[#a | words]."
            action = {"do": "pin", "on": refs[0], "q": words[:80]}
            obs = f"Pinning pictures of {words!r} on #{refs[0]}."
            if self.canvas is not None and hasattr(self.canvas, "pick_pictures"):
                pics = self.canvas.pick_pictures([words], words, per=2)
                action["pictures"] = pics
                if not pics:
                    return f"No picture of {words!r} fitted the board; nothing was pinned. Try other words."
                obs = f"Pinned on #{refs[0]}: " + "; ".join(p.get("title", "a picture")[:60] for p in pics)
        elif tool == "dress":
            action = {"do": "dress", "from": refs, "mood": words[:80]}
            obs = f"A new outfit of real garments from {', '.join('#' + r for r in refs)}" + (
                f", leaning {words}." if words else ".")
        else:  # refit
            if not words:
                return "refit needs the change in words: refit[#a | more streetwear]."
            action = {"do": "refine", "on": refs[0], "text": words[:120], "change": self._change(words)}
            obs = f"Outfit #{refs[0]} is being changed: {words}."
        self._actions.append(action)
        if self.on_visit:
            label = {"link": "Threading", "note": "Writing a note", "pin": "Finding pictures", "dress": "Dressing from it",
                     "refine": "Changing the outfit"}[action["do"]]
            self.on_visit(action.get("b") or action.get("on") or (action.get("from") or [None])[0], label)
        if self.on_action:
            self.on_action(action)
        return obs

    def _change(self, words: str) -> dict:
        """What a change in words does to an outfit (the same reading as the ask bar), or a mood to lean to."""
        try:
            from fg.shop.route import refinement
            if self.shopper is not None and getattr(self.shopper, "ready", False):
                q = self.shopper.parse(words)
            else:
                from fg.shop.query import parse
                q = parse(words)
            change = refinement(words, q)
        except Exception:  # noqa: BLE001
            change = None
        return change or {"mood": words}

    def _tool_goes_with(self, arg: str) -> str:
        """Outfit compatibility from the Polyvore goes_with table (lazy-loaded).

        Emits a deterministic compatibility card to the canvas; returns the
        human summary as the reasoning observation.
        """
        if self.compat is None:
            try:
                from fg.capabilities.personal_stylist.compatibility import OutfitCompatibility
                self.compat = OutfitCompatibility()
            except Exception as exc:  # noqa: BLE001
                return f"Compatibility knowledge unavailable ({exc})."
        result = self.compat.run(arg)
        data = result.data
        if data.get("ready") and (data.get("suggestions") or data.get("score")):
            from fg.brain import cards
            self._emit(cards.build_compat_card(
                data.get("have", []), data.get("suggestions", []), data.get("score")))
        return result.text

    def _tool_forecast(self, arg: str) -> str:
        """New-product sales forecast from VISUELLE (lazy-loaded); emits a card."""
        if self.forecaster is None:
            try:
                from fg.capabilities.understand.trend_forecast import TrendForecast
                self.forecaster = TrendForecast()
            except Exception as exc:  # noqa: BLE001
                return f"Forecast capability unavailable ({exc})."
        result = self.forecaster.run(arg)
        if result.data.get("trajectory"):
            from fg.brain import cards
            self._emit(cards.build_forecast_card(result.data.get("matched_on", {}), result.data))
        return result.text

    def _tool_shop(self, arg: str) -> str:
        """Real products from the live catalogue; emits a shop or outfit card."""
        if self.shopper is None or not self.shopper.ready:
            return "The product catalogue is not available; do not name products or prices."
        card = self.shopper.ask(arg)
        if card.get("items") or card.get("slots"):
            self._emit(card)
        return card["text"]

    def _capability(self, tool: str, arg: str) -> str:
        """Runs a capability tool → a typed card (style/brand/trend), grounded in
        KG + RAG. The card goes to the canvas; a short summary feeds the loop."""
        from fg.brain import cards

        builder = getattr(cards, self._CARD_BUILDERS[tool])
        extra: dict[str, Any] = {"lang": self._lang}
        if tool == "style":
            extra["person"] = self._person
        if tool == "trend":                   # what this run found on the web is the trend's fresh evidence
            extra["findings"] = "\n".join(f"- {r['title']}: {r['snippet'][:180]}" for r in self._collected[:8])
            extra["n_sources"] = len(self._collected)
        try:
            card = builder(self.llm, arg, self.context_builder, **extra)
        except ValueError as exc:             # the model's JSON broke off past repair: no card rather than raw JSON
            return f"No card: {exc}."
        if tool == "trend" and self._collected:
            card["sources"] = [r["url"] for r in self._collected[:5] if r.get("url")]
        card = self._emit(card)
        # Observation for the reasoning loop = the card's human summary.
        return card.get("text") or card.get("title") or card.get("verdict") or "(card produced)"

    def _tool_search(self, query: str, sources: list[str]) -> str:
        from fg.tools.web_search import web_search

        results = web_search(query, self.k)
        if not results:
            return "No web results (or search unavailable)."
        lines: list[str] = []
        for r in results:
            if r["url"]:
                sources.append(r["url"])
                if r["url"] not in self._seen_urls:   # remember for post-answer ingestion
                    self._seen_urls.add(r["url"])
                    self._collected.append(r)
            lines.append(f"- {r['title']}: {r['snippet'][:200]} ({r['url']})")
        return "\n".join(lines)

    # ---- autonomous knowledge growth ---------------------------------

    def ingest_collected(self, *, fetch_pages: bool = True, max_chunks_per_page: int = 2) -> dict:
        """Folds the web results seen this run into the KG (+ RAG).

        Call *after* :meth:`run` so answering stays fast; the agent then grows its
        own knowledge from exactly what it read. No-op if nothing was searched or
        neither a KG nor an indexer is attached.

        Returns:
            Ingestion stats (``{"triples_added","chunks_indexed","sources"}``) or
            ``{}`` if there was nothing to do.
        """
        if not self._collected or (self.kg is None and self.indexer is None):
            return {}
        from fg.tools.web_search import ingest_results

        return ingest_results(
            self._collected, self.llm, kg=self.kg, indexer=self.indexer,
            fetch_pages=fetch_pages, max_chunks_per_page=max_chunks_per_page,
        )

    def _tool_kg(self, entity: str) -> str:
        if self.kg is None:
            return "Knowledge graph unavailable."
        from fg.brain import cards

        card = cards.build_lineage_card(self.kg, entity)
        market = self.shopper.market(entity) if self.shopper is not None and self.shopper.ready else None
        if card is not None and market:
            card["market"] = market
        if card is not None:
            self._emit(card)                  # deterministic lineage card for the canvas
        facts = self.kg.facts_as_text(entity, limit=20)
        if hasattr(self.kg, "conn"):
            from fg.kg.house import house_page, page_text, split_facts
            page = house_page(self.kg, entity)
            shown, _ = split_facts(self.kg.outgoing(entity))
            facts = ([page_text(page)] if page else []) + [
                f"{entity} {f['relation'].replace('_', ' ')} {f['object']}" for f in shown[:20]] or facts
        out = "\n".join(f"- {f}" for f in facts) if facts else f"No KG facts for {entity!r}."
        if market:
            out += (f"\n- in the shops now: {market['items']} items, median {market['median']} €, "
                    f"mostly {', '.join(market['kinds'][:3])} (prices seen {market['as_of']})")
        return out


def _tidy(answer: str) -> str:
    """The final answer without the link lists small models like to append (the sources are shown apart)."""
    lines = [ln for ln in answer.strip().splitlines()
             if not re.match(r"^\s*(?:[-*\d.]+\s*)?(?:sources?:?\s*)?\[?[^\s]*\]?\(?https?://\S+\)?\s*$", ln, re.I)
             and not re.match(r"^\s*sources?:\s*$", ln, re.I)]
    return "\n".join(lines).strip() or answer.strip()
