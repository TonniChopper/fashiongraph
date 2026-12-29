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
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger: logging.Logger = logging.getLogger(__name__)


class SelItem(BaseModel):
    """One canvas object the user selected (the referent for 'this')."""
    type: str = "card"
    text: str = ""
    data: dict = Field(default_factory=dict)


class ChatIn(BaseModel):
    """Request body for /agent and /chat."""
    message: str
    selection: list[SelItem] = Field(default_factory=list)
    max_steps: int = 4
    learn: bool = True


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


def _make_agent(body: "ChatIn", **hooks: Any) -> Any:
    """The agent with every tool attached; ``hooks`` are the streaming callbacks."""
    from fg.brain.agent import ReActAgent
    return ReActAgent(
        _llm(), kg=_kg(), indexer=_indexer() if body.learn else None, context_builder=_context(),
        compat=_compat(), forecaster=_forecaster(), shopper=_shopper(), max_steps=body.max_steps, **hooks)


def create_app() -> Any:
    """Builds and returns the FastAPI application."""
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(title="FashionGraph API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "kg": _kg() is not None,
            "rag": _indexer() is not None,
        }

    def _run_agent(body: "ChatIn") -> dict:
        """Shared agent run for /agent and /chat."""
        agent = _make_agent(body)
        try:
            res = agent.run(body.message, context=_render_selection(body.selection))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"Agent failed: {exc}") from exc
        learned = agent.ingest_collected() if body.learn else {}
        # Canvas payload: the typed cards the capabilities produced (style / brand_dna
        # / trend / lineage), then source cards. The prose answer rides alongside for
        # the chat panel.
        cards = list(res.cards)
        cards += [{"type": "source", "url": u} for u in dict.fromkeys(res.sources)]
        if not res.cards:                       # plain conversational reply → one answer card
            cards.insert(0, {"type": "answer", "text": res.answer})
        return {
            "answer": res.answer,
            "sources": list(dict.fromkeys(res.sources)),
            "trace": res.trace,
            "learned": learned,
            "cards": cards,
        }

    @app.post("/agent")
    def agent(body: ChatIn) -> dict:
        """The one router: styling, brand DNA, trends, lineage, live facts — the
        agent picks the tool. Returns an answer + canvas cards + sources."""
        return _run_agent(body)

    @app.post("/agent/stream")
    def agent_stream(body: ChatIn):
        """Same router, streamed (SSE): live `step` + `card` events, then `final`.
        Lets the canvas show thinking and place cards incrementally."""
        import json
        import queue
        import threading
        from fastapi.responses import StreamingResponse

        q: "queue.Queue" = queue.Queue()
        emit = lambda kind, **d: q.put({"type": kind, **d})

        def work() -> None:
            try:
                agent = _make_agent(body, on_step=lambda m: emit("step", text=m),
                                    on_card=lambda c: emit("card", card=c))
                res = agent.run(body.message, context=_render_selection(body.selection))
                learned = agent.ingest_collected() if body.learn else {}
                emit("final", answer=res.answer,
                     sources=list(dict.fromkeys(res.sources)), learned=learned)
            except Exception as exc:  # noqa: BLE001
                emit("error", message=str(exc))
            q.put(None)

        threading.Thread(target=work, daemon=True).start()

        def gen():
            while True:
                item = q.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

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
        data = await file.read()
        suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
        tmp = Path(tempfile.gettempdir()) / f"fg_upload{suffix}"
        tmp.write_bytes(data)
        from fg.brain.output_contract import Depth, Format, OutputContract
        try:
            result = _reviewer().run({"image_path": str(tmp), "occasion": occasion},
                                     OutputContract(Depth.SURFACE, Format.CHAT))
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
                imgs.append(encode_image(await f.read()))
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
            text = llm.chat([Message("system", system), user], max_tokens=380)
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
        raw = [await f.read() for f in files]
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
        raw = await file.read()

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
