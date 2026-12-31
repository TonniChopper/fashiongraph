"""FastAPI serving layer — exposes the FashionGraph brain over HTTP.

Thin wrappers over the pieces the CLI already uses, so the web front end (React +
tldraw canvas) and any client share one backend:

* ``GET  /health``   — liveness + which components loaded.
* ``POST /chat``     — the autonomous ReAct agent (KG + live web search); answers
                       with citations and (optionally) grows the KG/RAG from what
                       it read.
* ``POST /analyze``  — Personal-Stylist look review from an uploaded photo.
* ``/shop/*``        — real garments from FashionDealRadar's live database: search, shop a
                       photo within a budget, a house's spirit, build around one piece.

Heavy components (LLM, KG, RAG, vision stack) are lazily initialised on first use
and cached, so importing/booting the app is cheap and a missing component degrades
gracefully instead of crashing startup.

Run::

    pip install fastapi uvicorn python-multipart
    uvicorn fg.api.app:app --reload --port 8000
"""

# NOTE: no ``from __future__ import annotations`` here — it breaks FastAPI's
# multipart (File/Form) schema generation for /analyze on pydantic v2.

import io
import logging
import re
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from fg.config import settings

logger: logging.Logger = logging.getLogger(__name__)


class SelItem(BaseModel):
    """One canvas object the user selected (the referent for 'this')."""
    type: str = "card"
    text: str = ""
    data: dict = Field(default_factory=dict)


class BoardItem(BaseModel):
    """One thing on the canvas, numbered so the stylist can act on it (``link[#2 > #5]``)."""
    ref: str
    kind: str = ""
    text: str = ""
    images: list[str] = Field(default_factory=list)   # addresses of its pictures (outfit pieces, board pictures, …)
    selected: bool = False
    total: float | None = None                        # outfits: price and pieces not in the person's size
    size_off: int = 0
    feeds: list[str] = Field(default_factory=list)    # moodboards: the outfits they are threaded into


class Turn(BaseModel):
    """One earlier turn of the conversation."""
    role: str = "user"
    text: str = ""


class ChatIn(BaseModel):
    """Request body for /agent and /chat."""
    message: str
    selection: list[SelItem] = Field(default_factory=list)
    board: list[BoardItem] = Field(default_factory=list)
    history: list[Turn] = Field(default_factory=list)
    max_steps: int = 6
    #: Fold what the agent read on the web into the graph and the passages; ``None`` = the profile's setting.
    learn: bool | None = None
    #: How far the stylist may go beyond the ask (``strict`` / ``balanced`` / ``free``); empty = the profile's setting.
    freedom: str = ""
    #: The caller's id for this run, so that ``/agent/stop/{run_id}`` can end it.
    run_id: str = ""
    #: A skill the router already chose (``critique``, ``style_board``, ``board_pictures``, ``trend``), and its target ``#n``.
    skill: str = ""
    target: str = ""
    #: Every picture already on the canvas (``src`` / ``image`` addresses): a new board brings new ones.
    seen: list[str] = Field(default_factory=list)


class ProfileIn(BaseModel):
    """A partial profile update; see ``fg.profile.FIELDS``."""
    name: str | None = None
    gender: str | None = None
    sizes: dict | None = None
    budget: int | float | str | None = None
    body: str | None = None
    city: str | None = None
    learn: bool | None = None
    freedom: str | None = None


class BootstrapIn(BaseModel):
    """Answers to the brand interview (``/bootstrap/questions``), by question id."""
    answers: dict = Field(default_factory=dict)
    full: bool = True


class UploadIn(BaseModel):
    """A picture from the board as a data URL, to be kept as a file."""
    data: str


class CompatIn(BaseModel):
    """Request body for /compatibility (outfit compatibility, from Polyvore).

    Provide ``have`` to get completions ("what goes with these"), ``outfit`` to
    score a full set, or both. Categories are fine-grained garment types
    (e.g. "Day Dresses", "Ankle Booties").
    """
    have: list[str] = Field(default_factory=list)
    outfit: list[str] = Field(default_factory=list)
    top_k: int = 5


class ShopAsk(BaseModel):
    """Free-text shopping request ("black wool coat under 300, women")."""
    text: str
    max_price: float | None = None
    gender: str | None = None


class ShopItem(BaseModel):
    """An action on one product."""
    item_id: int
    cheaper: bool = False
    value: int = 0


class Recipe(BaseModel):
    """What an outfit is made from; see ``Shopper.make``."""
    looks: list[int] = []
    items: list[int] = []
    words: str = ""
    street: list[int] = []
    palette: list[str] = []
    tones: list[str] = []
    roles: list[str] = []
    look: int | None = None
    house: str | None = None
    item_id: int | None = None
    query: str | None = None
    pieces: list[dict] = []
    title: str | None = None
    variant: int = 0
    budget: float | None = None
    gender: str | None = None
    pins: list[int] = []
    without: list[str] = []
    colours: dict[str, str] = {}
    mood: str = ""
    avoid: str = ""


class RouteIn(BaseModel):
    """One line of text; ``current``: there is an outfit on screen it may refer to."""
    text: str
    current: bool = False


class ForecastIn(BaseModel):
    """Request body for /trend/forecast (VISUELLE sales trajectory)."""
    category: str = ""
    color: str = ""
    fabric: str = ""
    season: str = ""


def _render_selection(items: list[SelItem]) -> str:
    """Turns selected canvas objects into a compact referent string."""
    lines = []
    for it in items:
        body = it.text or (", ".join(f"{k}: {v}" for k, v in it.data.items()) if it.data else "")
        lines.append(f"- ({it.type}) {body}".rstrip())
    return "\n".join(lines)

def _vlm() -> Any:
    """The vision model (qwen2.5vl by default), or ``None`` if it cannot be built."""
    if "vlm" not in _state:
        try:
            from fg.llm import get_llm
            _state["vlm"] = get_llm(vision=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Vision model unavailable (%s).", exc)
            _state["vlm"] = None
    return _state["vlm"]


def _reader() -> Any:
    """Words for the pictures on the canvas, from the image encoder."""
    if "reader" not in _state:
        from fg.brain.pictures import Reader

        def archive() -> Any:
            shop = _state.get("shopper")
            return shop.archive.V if shop is not None and getattr(shop, "archive", None) is not None else None
        _state["reader"] = Reader(_embedder, archive)
    return _state["reader"]


def _director(body: "ChatIn", emit: Any) -> Any:
    """The director for one request: skills for the familiar ones, the agent for the rest."""
    from fg.brain.director import Director
    d = Director(_llm(), vlm=_vlm, kg=_kg(), shopper=_shopper(), reader=_reader(), context_builder=_context(),
                 make_agent=lambda **hooks: _make_agent(body, **hooks), emit=emit)
    d.seen = set(body.seen[:600])
    return d


def _direct(director: Any, body: "ChatIn") -> Any:
    from fg import profile
    me = profile.load()
    return director.run(body.message, board=[b.model_dump() for b in body.board], skill=body.skill or None,
                        target=body.target or None, context=_render_selection(body.selection),
                        history=[t.model_dump() for t in body.history], person=profile.as_text(me),
                        budget=float(me["budget"]) if me.get("budget") else None, freedom=body.freedom or me.get("freedom", "balanced"))


def _render_board(items: list[BoardItem]) -> str:
    """The canvas as numbered lines, the newest last; long boards keep their latest 30 things."""
    return "\n".join(f"#{it.ref} ({it.kind}) {it.text[:320]}".rstrip() for it in items[-30:])


#: Lazy singleton cache for expensive components.
_state: dict[str, Any] = {}


def _llm() -> Any:
    if "llm" not in _state:
        from fg.llm import get_llm
        _state["llm"] = get_llm()
    return _state["llm"]


def _kg() -> Any:
    if "kg" not in _state:
        try:
            from fg.kg.store import KnowledgeGraph
            _state["kg"] = KnowledgeGraph()
        except Exception as exc:  # noqa: BLE001
            logger.warning("KG unavailable (%s).", exc)
            _state["kg"] = None
    return _state["kg"]


def _indexer() -> Any:
    if "indexer" not in _state:
        try:
            from fg.rag.indexer import FashionKnowledgeIndexer
            _state["indexer"] = FashionKnowledgeIndexer()
        except Exception as exc:  # noqa: BLE001
            logger.warning("RAG indexer unavailable (%s).", exc)
            _state["indexer"] = None
    return _state["indexer"]


def _retriever() -> Any:
    """RAG *read* side — a FashionRetriever (the indexer is write-only)."""
    if "retriever" not in _state:
        try:
            from fg.rag.retriever import FashionRetriever
            _state["retriever"] = FashionRetriever()
        except Exception as exc:  # noqa: BLE001
            logger.warning("RAG retriever unavailable (%s).", exc)
            _state["retriever"] = None
    return _state["retriever"]


def _context() -> Any:
    """Builds a ContextBuilder (KG + RAG) for grounding the capability tools."""
    if "context" not in _state:
        from fg.brain.context_builder import ContextBuilder
        _state["context"] = ContextBuilder(_retriever(), kg=_kg())
    return _state["context"]


def _reviewer() -> Any:
    """Builds the look-review capability once (mirrors the CLI composition root)."""
    if "reviewer" not in _state:
        from fg.brain.context_builder import ContextBuilder
        from fg.capabilities.personal_stylist.look_review import LookReview
        from fg.llm import get_llm
        from fg.vision.perception import build_perception_stack

        try:
            llm = get_llm(vision=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Vision LLM unavailable (%s) — text fallback.", exc)
            llm = _llm()
        stack = build_perception_stack(_embedder(), on_note=lambda m: logger.info("perception: %s", m))
        _state["segmenter"] = stack.segmenter
        ctx = ContextBuilder(_retriever(), kg=stack.kg or _kg())
        _state["reviewer"] = LookReview(
            llm, embedder=stack.embedder, segmenter=stack.segmenter,
            visual_index=stack.visual_index, aesthetic_scorer=stack.aesthetic_scorer,
            movement_matcher=stack.movement_matcher,
            style_viewpoints=stack.style_viewpoints, kg_linker=stack.kg_linker,
            runway_linker=stack.runway_linker, styling_detector=stack.styling_detector, kg=stack.kg,
            context_builder=ctx, vision=True,
        )
    return _state["reviewer"]


def _compat() -> Any:
    """Loads the outfit-compatibility capability once (Polyvore goes_with table)."""
    if "compat" not in _state:
        from fg.capabilities.personal_stylist.compatibility import OutfitCompatibility
        _state["compat"] = OutfitCompatibility()
    return _state["compat"]


def _forecaster() -> Any:
    """Loads the trend-forecast capability once (VISUELLE sales trajectories)."""
    if "forecaster" not in _state:
        from fg.capabilities.understand.trend_forecast import TrendForecast
        _state["forecaster"] = TrendForecast()
    return _state["forecaster"]


def _embedder() -> Any:
    """The one FashionSigLIP instance, shared by look review and the shop (``None`` without torch)."""
    if "embedder" not in _state:
        try:
            from fg.vision.embedder import FashionEmbedder
            _state["embedder"] = FashionEmbedder()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fashion embedder unavailable (%s).", exc)
            _state["embedder"] = None
    return _state["embedder"]


def _segmenter() -> Any:
    if "segmenter" not in _state:
        try:
            from fg.vision.segmentation import GarmentSegmenter
            _state["segmenter"] = GarmentSegmenter()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Garment segmenter unavailable (%s).", exc)
            _state["segmenter"] = None
    return _state["segmenter"]


def _open_image(raw: bytes) -> Any:
    from fastapi import HTTPException
    from PIL import Image
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, "That file is not an image.") from exc


@lru_cache(maxsize=128)
def _photo_vector(raw: bytes) -> Any:
    """A photo's embedding; remembered, because a moodboard is fitted again after every change."""
    return _embedder().encode_images([_open_image(raw)])[0]


_shop_lock = threading.Lock()


def _shopper() -> Any:
    """The shop over FashionDealRadar's database (a few seconds on first use)."""
    with _shop_lock:
        if "shopper" not in _state:
            try:
                from fg.shop.stylist import build_shopper
                _state["shopper"] = build_shopper(kg=_kg(), embedder=_embedder, segmenter=_segmenter)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Shop unavailable (%s).", exc)
                _state["shopper"] = None
        return _state["shopper"]


def _learns(body: "ChatIn") -> bool:
    """Whether this run may grow the graph from the web: the request says, else the profile (off by default)."""
    if body.learn is not None:
        return body.learn
    from fg import profile
    return bool(profile.load().get("learn"))


def _make_agent(body: "ChatIn", **hooks: Any) -> Any:
    """The agent with every tool attached; ``hooks`` are the streaming callbacks."""
    from fg.brain.agent import ReActAgent
    steps = hooks.pop("max_steps", body.max_steps)        # the director may ask for a short run (a flourish)
    return ReActAgent(
        _llm(), kg=_kg(), indexer=_indexer() if _learns(body) else None, context_builder=_context(),
        compat=_compat(), forecaster=_forecaster(), shopper=_shopper(), max_steps=max(1, min(steps, 8)), **hooks)


#: Agent runs in progress, by the caller's run id, so that Stop reaches them.
_runs: dict[str, Any] = {}


def create_app() -> Any:
    """Builds and returns the FastAPI application."""
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(title="FashionGraph API", version="0.1.0")

    @app.on_event("startup")
    async def _more_threads() -> None:
        """Every plain endpoint runs on a worker thread, 40 by default. A canvas full of web pictures (each fetched
        through /image, some from slow hosts) used them all up, and then even /health and /route waited."""
        import anyio.to_thread
        anyio.to_thread.current_default_thread_limiter().total_tokens = 200
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(                                 # credentials only for named origins, never for "*"
        CORSMiddleware, allow_origins=origins, allow_credentials="*" not in origins,
        allow_methods=["*"], allow_headers=["*"],
    )
    limit = settings.max_upload_mb * 1024 * 1024
    if not logging.getLogger("fg").handlers:            # our own lines in the uvicorn terminal, not only uvicorn's
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", "%H:%M:%S"))
        logging.getLogger("fg").addHandler(h)
        logging.getLogger("fg").setLevel(logging.INFO)

    @app.middleware("http")
    async def _slow(request: Any, call_next: Any) -> Any:
        """Says in the terminal which request took long, so a stall can be told apart from a slow model."""
        import time
        t = time.monotonic()
        response = await call_next(request)
        took = time.monotonic() - t
        if took > 3 and request.url.path != "/agent/stream":
            logger.info("%s %s took %.0f s", request.method, request.url.path, took)
        return response

    async def _bytes(f: Any) -> bytes:
        """An uploaded file, refused when it is larger than ``FG_MAX_UPLOAD_MB``."""
        data = await f.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"The file is larger than {settings.max_upload_mb} MB.")
        return data

    @app.get("/health")
    def health() -> dict:
        """What is running: the language models, the catalogue, the graph. The front end shows what is missing."""
        llm = _llm()
        models = llm.available() if hasattr(llm, "available") else {"up": True, "chat_ready": True, "vision_ready": True}
        shop = _state.get("shopper")
        status = shop.catalog.status() if shop is not None else {"ready": False, "loading": "shopper" not in _state}
        return {
            "status": "ok",
            "llm": {"backend": settings.llm_backend, **models},
            "shop": {k: status.get(k) for k in ("ready", "loading", "items", "shops", "as_of")},
            "kg": _state.get("kg") is not None,
        }

    def _run_agent(body: "ChatIn") -> dict:
        """Shared agent run for /agent and /chat."""
        director = _director(body, lambda kind, **d: None)
        try:
            res = _direct(director, body)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"Agent failed: {exc}") from exc
        agent = director.agent
        learned = agent.ingest_collected() if agent is not None and _learns(body) else {}
        # Canvas payload: the typed cards the tools made, and one answer card that carries the sources
        # (sources are a footer, never cards of their own). Canvas actions ride alongside.
        cards = list(res.cards)
        if res.answer and (not cards or res.sources or len(res.answer) > 160):
            cards.append({"type": "answer", "text": res.answer, "sources": res.sources[:5]})
        return {
            "answer": res.answer,
            "sources": res.sources,
            "trace": res.trace,
            "learned": learned,
            "cards": cards,
            "actions": res.actions,
        }

    @app.post("/agent")
    def agent(body: ChatIn) -> dict:
        """The one router: styling, brand DNA, trends, lineage, live facts — the
        agent picks the tool. Returns an answer + canvas cards + sources."""
        return _run_agent(body)

    @app.post("/agent/stream")
    def agent_stream(body: ChatIn):
        """Same router, streamed (SSE): live `step`, `card` and `action` events, then `final`.
        Lets the canvas show thinking and place cards incrementally."""
        import json
        import queue
        import uuid
        from fastapi.responses import StreamingResponse

        q: "queue.Queue" = queue.Queue()
        emit = lambda kind, **d: q.put({"type": kind, **d})

        rid = body.run_id or uuid.uuid4().hex
        director = _director(body, emit)
        _runs[rid] = director

        def work() -> None:
            from fg.llm.ollama_backend import watch
            beat = {"t": 0.0}

            def progress(tokens: int, seconds: float) -> bool:
                if seconds - beat["t"] >= 2 or tokens == 1:   # every couple of seconds is enough for the canvas
                    beat["t"] = seconds
                    emit("progress", tokens=tokens, seconds=round(seconds))
                return not director.stopped
            watch(progress)
            try:
                res = _direct(director, body)
                agent = director.agent
                learned = agent.ingest_collected() if agent is not None and _learns(body) and not director.stopped else {}
                emit("final", answer=res.answer, sources=res.sources, learned=learned, stopped=director.stopped,
                     skill=(res.trace[0][6:] if res.trace and res.trace[0].startswith("skill:") else "chat"))
            except Exception as exc:  # noqa: BLE001
                logging.getLogger("fg.agent").exception("stylist run failed")
                emit("error", message=str(exc) or type(exc).__name__)
            finally:
                watch(None)
                _runs.pop(rid, None)
            q.put(None)

        threading.Thread(target=work, daemon=True).start()

        async def gen():
            """Reads the run's events without holding a worker thread for the minutes a large model takes."""
            import asyncio
            import time
            try:
                yield f"data: {json.dumps({'type': 'start', 'run_id': rid})}\n\n"
                quiet = time.monotonic()
                while True:
                    try:
                        item = q.get_nowait()
                    except queue.Empty:
                        if time.monotonic() - quiet > 15:   # a slow model: keep the line open with a comment
                            quiet = time.monotonic()
                            yield ": still working\n\n"
                        await asyncio.sleep(0.15)
                        continue
                    quiet = time.monotonic()
                    if item is None:
                        break
                    yield f"data: {json.dumps(item)}\n\n"
            finally:                                   # the page went away: no point in thinking on
                director.stop()

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/agent/stop/{run_id}")
    def agent_stop(run_id: str) -> dict:
        """Ends an agent run after its current step (the Stop button)."""
        agent = _runs.get(run_id)
        if agent is not None:
            agent.stop()
        return {"stopped": agent is not None}

    # ---- the person: profile, taste ----
    @app.get("/profile")
    def get_profile() -> dict:
        from fg import profile
        return profile.load()

    @app.post("/profile")
    def set_profile(body: ProfileIn) -> dict:
        """Updates the fields that are given; the shop and the agent use them from the next request on."""
        from fg import profile
        return profile.save({k: v for k, v in body.model_dump().items() if v is not None})

    @app.get("/taste")
    def taste_status() -> dict:
        """How much the shop knows about the person's taste."""
        shop = _state.get("shopper")
        votes = shop.taste.votes() if shop is not None and shop.taste is not None else {}
        return {"votes": len(votes), "liked": sum(v > 0 for v in votes.values())}

    @app.get("/taste/consult")
    def taste_consult(gender: str = "", seed: int | None = None) -> dict:
        """Twenty garments, as different from each other as possible, to like or pass on."""
        return _shop(lambda s: s.consult(gender or None, seed))

    @app.delete("/taste")
    def taste_forget() -> dict:
        """Forgets every like and dislike."""
        return _shop(lambda s: s.forget_taste())

    @app.get("/shop/liked")
    def shop_liked() -> dict:
        """What the person liked that is still in stock."""
        return _shop(lambda s: s.liked())

    # ---- the brand interview ----
    @app.get("/bootstrap/questions")
    def bootstrap_questions() -> list:
        from fg.capabilities.strategize.bootstrapper import QUESTIONS
        return [{"id": q.id, "prompt": q.prompt, "hint": q.hint} for q in QUESTIONS]

    @app.post("/bootstrap")
    def bootstrap(body: BootstrapIn) -> dict:
        """The interview's answers become a brand: a Brand DNA card (palette, codes) and, with ``full``, the
        brand book (positioning, signature, a starter collection, first steps)."""
        from fg.brain.agent import language_of
        from fg.brain.cards import build_brand_card
        answers = {k: str(v).strip() for k, v in body.answers.items() if str(v or "").strip()}
        if not answers:
            raise HTTPException(422, "Answer at least one question.")
        lang = language_of(" ".join(answers.values()))
        brief = "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in answers.items())
        try:
            card = build_brand_card(_llm(), f"Define this new brand from its founder's answers: {brief}",
                                    _context(), lang=lang)
            out = {"cards": [card]}
            if body.full:
                from fg.capabilities.strategize.bootstrapper import BrandBootstrapper
                doc = BrandBootstrapper(_llm(), _context()).run(answers)
                out["cards"].append({"type": "answer", "title": "Brand book", "text": doc.text, "sources": doc.sources[:5]})
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"The language model did not answer ({exc}). Is Ollama running?") from exc
        return out

    # ---- pictures kept by the server, so boards stay small ----
    _uploads = settings.data_dir / "uploads"

    @app.post("/uploads")
    def upload(body: UploadIn) -> dict:
        """Keeps a data-URL picture as a file and returns its address; the same picture keeps one address."""
        import base64
        import hashlib
        m = re.match(r"data:image/(png|jpe?g|webp|gif);base64,(.+)", body.data, re.S)
        if not m:
            raise HTTPException(422, "Not a picture.")
        raw = base64.b64decode(m[2])
        if len(raw) > limit:
            raise HTTPException(413, f"The picture is larger than {settings.max_upload_mb} MB.")
        ext = {"jpeg": "jpg"}.get(m[1], m[1])
        name = f"{hashlib.sha1(raw).hexdigest()[:20]}.{ext}"
        _uploads.mkdir(parents=True, exist_ok=True)
        if not (_uploads / name).exists():
            (_uploads / name).write_bytes(raw)
        return {"url": f"/uploads/{name}"}

    @app.get("/uploads/{name}")
    def uploaded(name: str):
        from fastapi.responses import FileResponse
        if not re.fullmatch(r"[0-9a-f]{20}\.(png|jpg|webp|gif)", name) or not (_uploads / name).exists():
            raise HTTPException(404, "No such picture.")
        return FileResponse(_uploads / name, headers={"Cache-Control": "max-age=31536000, immutable"})

    # ---- boards: server-side save / load ----
    _boards_dir = Path(_state.get("boards_dir") or "data/boards")

    class Board(BaseModel):
        id: str = ""
        name: str = "Untitled board"
        state: dict = Field(default_factory=dict)

    @app.get("/boards")
    def list_boards() -> list:
        _boards_dir.mkdir(parents=True, exist_ok=True)
        out = []
        for p in sorted(_boards_dir.glob("*.json")):
            try:
                d = __import__("json").loads(p.read_text())
                out.append({"id": p.stem, "name": d.get("name", p.stem),
                            "saved": p.stat().st_mtime})
            except Exception:  # noqa: BLE001
                continue
        return out

    @app.get("/boards/{board_id}")
    def get_board(board_id: str) -> dict:
        import json as _j
        p = _boards_dir / f"{board_id}.json"
        if not p.exists():
            raise HTTPException(404, "No such board.")
        return _j.loads(p.read_text())

    @app.post("/boards")
    def save_board(board: Board) -> dict:
        import json as _j
        import re
        import time
        _boards_dir.mkdir(parents=True, exist_ok=True)
        bid = board.id or (re.sub(r"[\W_]+", "-", board.name.lower()).strip("-") or "board")
        data = {"id": bid, "name": board.name, "state": board.state, "saved": time.time()}
        (_boards_dir / f"{bid}.json").write_text(_j.dumps(data))
        return {"id": bid, "name": board.name}

    @app.delete("/boards/{board_id}")
    def delete_board(board_id: str) -> dict:
        (_boards_dir / f"{board_id}.json").unlink(missing_ok=True)
        return {"deleted": board_id}

    @app.post("/chat")
    def chat(body: ChatIn) -> dict:
        """Alias of /agent (free-form chat)."""
        return _run_agent(body)

    @app.post("/analyze")
    async def analyze(file: UploadFile = File(...), occasion: str = Form("")) -> dict:
        """Reviews an uploaded outfit photo (garments, styling, lineage, sources)."""
        data = await _bytes(file)
        suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
        tmp = Path(tempfile.gettempdir()) / f"fg_upload{suffix}"
        tmp.write_bytes(data)
        from fg.brain.output_contract import Depth, Format, OutputContract
        from fastapi.concurrency import run_in_threadpool
        try:                                           # on a worker thread: a slow model must not stall the server
            result = await run_in_threadpool(lambda: _reviewer().run({"image_path": str(tmp), "occasion": occasion},
                                                                     OutputContract(Depth.SURFACE, Format.CHAT)))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"Analyze failed: {exc}") from exc
        from fg.brain.cards import build_look_card

        garments = result.data.get("garments", [])
        return {
            "review": result.text,
            "garments": garments,
            "occasion": occasion,
            "sources": result.sources,
            "card": build_look_card(result.text, garments, result.sources, result.data),
        }

    @app.post("/compose")
    async def compose(files: list[UploadFile] = File(default=[]), note: str = Form("")) -> dict:
        """Reviews several garments/looks together as one outfit (one vision call)."""
        from fg.llm import get_llm
        from fg.llm.base import Message, encode_image

        imgs = []
        for f in files:
            try:
                imgs.append(encode_image(await _bytes(f)))
            except Exception:  # noqa: BLE001
                continue
        if not imgs and not note:
            raise HTTPException(400, "Nothing to compose.")
        try:
            llm = get_llm(vision=True)
        except Exception:  # noqa: BLE001
            llm = _llm()
        system = ("You are an expert stylist composing a set of pieces into ONE outfit. "
                  "Look at all the images together. In a tight paragraph: does this group "
                  "work as a single look, what's the read, and 2–3 concrete moves to make "
                  "it cohere. Keep it short unless there's genuinely more to say.")
        user = Message("user", (note or "Compose and review these pieces as one outfit."), images=imgs)
        try:
            from fastapi.concurrency import run_in_threadpool
            text = await run_in_threadpool(lambda: llm.chat([Message("system", system), user], max_tokens=380))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"Compose failed: {exc}") from exc
        return {"answer": text, "card": {"type": "look", "review": text, "garments": [],
                                         "text": text[:180]}}

    @app.post("/compatibility")
    def compatibility(body: CompatIn) -> dict:
        """Outfit compatibility: complete-the-look suggestions and/or outfit scoring.

        Category-level ``goes_with`` learned from Polyvore (lift-normalised). Returns
        the capability's readable summary plus a structured payload for the canvas.
        """
        result = _compat().run({"have": body.have, "outfit": body.outfit,
                                "top_k": body.top_k})
        return {"text": result.text, "data": result.data, "sources": result.sources}

    @app.post("/trend/forecast")
    def trend_forecast(body: ForecastIn) -> dict:
        """New-product sales forecast (attribute-conditioned, from VISUELLE).

        Returns a readable verdict, the structured forecast (trajectory + band,
        demand, confidence), and a forecast card with sparkline data for the canvas.
        """
        attrs = {"category": body.category, "color": body.color,
                 "fabric": body.fabric, "season": body.season}
        result = _forecaster().run(attrs)
        from fg.brain.cards import build_forecast_card
        card = build_forecast_card(attrs, result.data) if result.data.get("trajectory") else None
        return {"text": result.text, "data": result.data, "sources": result.sources, "card": card}

    # ---- shop: real garments from FashionDealRadar's live database ----
    def _shop(run) -> dict:
        shop = _shopper()
        if shop is None or not shop.ready:
            raise HTTPException(503, "No product catalogue: FashionDealRadar's database was not found (FG_RADAR_DB).")
        try:
            shop.catalog.refresh()
            return run(shop)
        except KeyError as exc:
            raise HTTPException(404, str(exc.args[0] if exc.args else exc)) from exc

    @app.get("/shop/status")
    def shop_status() -> dict:
        """What the catalogue holds. The first call starts loading it and returns at once."""
        if "shopper" not in _state:
            threading.Thread(target=_shopper, daemon=True).start()
            return {"ready": False, "loading": True}
        shop = _state["shopper"]
        return shop.catalog.status() if shop is not None else {"ready": False}

    @app.post("/shop/ask")
    def shop_ask(body: ShopAsk) -> dict:
        """Free text → a card with products or a whole outfit."""
        return _shop(lambda s: s.ask(body.text, max_price=body.max_price, gender=body.gender))

    @app.post("/shop/look")
    async def shop_look(files: list[UploadFile] = File(...), recipe: str = Form("{}")) -> dict:
        """Like ``/shop/outfit`` for a moodboard that holds photos of the person's own."""
        from fastapi.concurrency import run_in_threadpool
        raw = [await _bytes(f) for f in files]
        r = Recipe.model_validate_json(recipe)

        def work(shop: Any) -> dict:
            from fg.shop.crops import crop_weight, garment_crops
            emb, heads = _embedder(), shop.catalog.heads
            fit = {k: getattr(r, k) for k in ("budget", "gender", "without", "colours", "mood", "avoid")}
            fit["pins"] = [shop.catalog.by_id[i] for i in r.pins if i in shop.catalog.by_id]
            board = dict(words=r.words, street=r.street, palette=r.palette, tones=r.tones)
            if emb is None or heads is None:           # without the vision model photos still give their colours
                card = shop.blend(r.looks, r.items, **board, **fit)
                return dict(card, note=f"{card['note']} Your photos count by colour only: the vision model is not "
                                       "running.".strip())
            vectors = [_photo_vector(b) for b in raw]
            # "auto": a picture that clearly shows clothes on somebody is an outfit, anything else a mood
            roles = [role if role in ("wear", "mood") else
                     ("wear" if sum(p > .5 for p in heads.presence(v, "photo").values()) >= 2 else "mood")
                     for v, role in zip(vectors, [*r.roles, *["auto"] * len(raw)])]
            photos = [v for v, x in zip(vectors, roles) if x == "wear"]
            if len(raw) == 1 and photos and not r.looks and crop_weight():
                fit["crops"] = garment_crops(_open_image(raw[0]), photos[0], heads, _segmenter(), emb)
            card = shop.blend(r.looks, r.items, photos, moods=[v for v, x in zip(vectors, roles) if x == "mood"],
                              **board, **fit)
            return dict(card, roles=roles)
        return await run_in_threadpool(_shop, work)

    @app.post("/shop/outfit")
    def shop_outfit(body: Recipe) -> dict:
        """Fits an outfit from a recipe: a new one, or one on screen with something changed."""
        return _shop(lambda s: s.make(body.model_dump()))

    @app.get("/shop/looks")
    def shop_looks(q: str = "", gender: str = "") -> list[dict]:
        """Runway looks to pin: one per house, or those a search finds ("Prada 1990s", "black velvet")."""
        return _shop(lambda s: s.library(q, gender or None))

    # ---- pictures of anything ----
    @app.get("/inspire")
    def inspire(q: str = "", source: str = "all", gender: str = "") -> dict:
        """Pictures for a moodboard. ``source``: web, art, runway, street, shop, or ``all`` of them mixed.
        ``missing`` names the sources that did not answer."""
        from concurrent.futures import ThreadPoolExecutor

        from fg.tools.images import search_art, search_web
        q = q.strip()
        shop = _shopper()
        ready = shop is not None and shop.ready
        if ready:
            shop.catalog.refresh()
        few = source == "all"
        ways: dict[str, Any] = {}
        if q and source in ("all", "web"):
            ways["web"] = lambda: search_web(q, 24 if few else 40)
        if q and source in ("all", "art"):
            ways["art"] = lambda: search_art(q, 8 if few else 30)
        if ready and source in ("all", "runway"):
            ways["runway"] = lambda: [dict(kind="look", **x) for x in shop.library(q, gender or None, 8 if few else 40)]
        if ready and source in ("all", "street"):
            ways["street"] = lambda: shop.on_street(q, 8 if few else 40)
        if ready and q and source == "shop":
            ways["shop"] = lambda: [dict(kind="garment", item=i) for i in shop.search(q, n=24)["items"]]
        with ThreadPoolExecutor(5) as pool:
            jobs = {k: pool.submit(w) for k, w in ways.items()}
            found = {}
            for k, job in jobs.items():
                try:
                    found[k] = job.result(timeout=20)
                except Exception as exc:  # noqa: BLE001 — one silent source must not empty the others
                    logger.warning("inspire: %s failed (%s)", k, exc)
                    found[k] = []
        mixed, rows = [], [list(v) for v in found.values()]
        while any(rows):                               # the web gives two for every one of the others
            for k, row in zip(found, rows):
                mixed += [row.pop(0) for _ in range(2 if k == "web" and few else 1) if row]
        return dict(pictures=mixed, missing=[k for k, v in found.items() if not v])

    @app.get("/image")
    def image(url: str):
        """A picture from the web through this backend, so that the browser may cut it and read its colours."""
        from fastapi.responses import Response

        from fg.tools.images import fetch_image
        try:
            raw = fetch_image(url)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(404, f"No picture there ({exc}).") from exc
        return Response(raw, media_type="image/png" if raw[:4] == b"\x89PNG" else "image/jpeg",
                        headers={"Cache-Control": "max-age=604800"})

    @app.get("/street/{i}.jpg")
    def street_photo(i: int):
        """A street photo from the local dataset."""
        from fastapi.responses import FileResponse
        shop = _shopper()
        path = shop.street.path(i) if shop is not None and shop.street is not None else None
        if path is None:
            raise HTTPException(404, "No such photo.")
        return FileResponse(path, headers={"Cache-Control": "max-age=604800"})

    @app.post("/cutout")
    async def cutout(file: UploadFile = File(...), what: str = Form("figure")):
        """Cuts the subject out of a picture: a transparent PNG, or 422 if there is no clear subject."""
        from fastapi.concurrency import run_in_threadpool
        from fastapi.responses import Response

        from fg.vision.cutout import cut_out
        raw = await _bytes(file)

        def work() -> bytes | None:
            got = cut_out(_open_image(raw), _segmenter(), what)
            if got is None:
                return None
            out = io.BytesIO()
            got[0].save(out, "PNG")
            return out.getvalue()
        png = await run_in_threadpool(work)
        if png is None:
            raise HTTPException(422, "No clear subject in this picture.")
        return Response(png, media_type="image/png")

    @app.post("/route")
    def route_text(body: RouteIn) -> dict:
        """What a line of text wants: refine the outfit on screen, a house page, the shop or the agent."""
        from fg.brain.intent import classify
        skill = classify(body.text)                    # the director's skills first: rules only, no graph or shop needed
        if skill:
            return {"to": skill}
        from fg.kg.house import house_keys, signed_houses
        from fg.shop.query import parse
        from fg.shop.route import route
        kg, shop = _kg(), _shopper()
        ready = shop is not None and shop.ready
        houses = house_keys(kg) if kg is not None else set()
        q = shop.parse(body.text) if ready else parse(body.text, houses, houses)
        got = route(body.text, q, current=body.current, houses=houses,
                    signed=signed_houses(kg) if kg is not None else ())
        return got if ready or got["to"] in ("house", "moodboard", "pictures") else {"to": "ask"}

    @app.get("/house/{name}")
    def house(name: str) -> dict:
        """A house: checked facts, its designers, its runway by decade and what the shops have."""
        from fg.kg.house import house_page, page_text
        page = house_page(_kg(), name) if _kg() is not None else None
        if page is None:
            raise HTTPException(404, f"No checked facts about {name}.")
        shop = _shopper()
        if shop is not None and shop.ready:
            page["market"] = shop.market(page["name"])
            looks = shop.archive.by_decade(page["key"]) if shop.archive is not None else {}
            words = {d["period"]: d["words"] for d in page["decades"]}
            page["decades"] = [dict(period=p, words=words.get(p, []), looks=[shop.reference(i) for i in ids])
                               for p, ids in looks.items() if ids]
        return dict(page, text=page_text(page))

    @app.post("/shop/similar")
    def shop_similar(body: ShopItem) -> dict:
        """Products that look like this one, optionally for less."""
        return _shop(lambda s: s.similar(body.item_id, cheaper=body.cheaper))

    @app.post("/shop/vote")
    def shop_vote(body: ShopItem) -> dict:
        """Remembers a like (+1), a dislike (−1) or takes the vote back (0)."""
        return _shop(lambda s: s.vote(body.item_id, body.value))

    @app.get("/shop/runway/{look}.jpg")
    def shop_runway(look: int):
        """A reference look from the local runway dataset."""
        from fastapi.responses import Response

        from fg.shop.looks import LookArchive
        img = LookArchive.image(look)
        if img is None:
            raise HTTPException(404, "No such look.")
        return Response(img, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    # Serve the built front end (if present) so the whole app is one process on one
    # port — no separate dev server, no CORS. Registered LAST so API routes win.
    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist.exists():
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="app")
        logger.info("Serving front end from %s", dist)

    return app


app = create_app()
