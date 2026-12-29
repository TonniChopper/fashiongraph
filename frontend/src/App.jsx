import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Canvas from "./Canvas.jsx";
import { AskBar, Detail, Library } from "./panels.jsx";
import { GarmentPhoto, totalOf } from "./nodes.jsx";
import { CARD_WIDTH } from "./cards.jsx";
import * as api from "./api.js";
import { NO_FIT, bounds, clean, day, eur, feeding, frameAt, freeSpot, heightOf, hug, migrate, sourcesOf, tidy, uid, widthOf, WIDTH } from "./board.js";

const STORE = "fg_canvas_v4", OLD = "fg_canvas_v3";
const WIDE = () => window.innerWidth > 900;

function load() {
  for (const key of [STORE, OLD]) {
    try { const s = JSON.parse(localStorage.getItem(key)); if (s?.nodes?.length) return migrate(s); } catch {}
  }
  return null;
}

function shrink(file, max = 700) {
  return new Promise((resolve, reject) => {
    const img = new Image(), url = URL.createObjectURL(file);
    img.onload = () => {
      const s = Math.min(1, max / Math.max(img.width, img.height)), c = document.createElement("canvas");
      c.width = Math.round(img.width * s); c.height = Math.round(img.height * s);
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url); resolve(c.toDataURL("image/jpeg", 0.86));
    };
    img.onerror = reject; img.src = url;
  });
}

function sketchImage(node) {
  const c = document.createElement("canvas"); c.width = 300; c.height = 400;
  const g = c.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, 300, 400); g.strokeStyle = "#111"; g.lineWidth = 2.6; g.lineJoin = g.lineCap = "round";
  for (const s of node.strokes || []) { g.beginPath(); s.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.stroke(); }
  return c.toDataURL("image/png");
}

/** A node in words, for the stylist. */
const inWords = (n, kids = []) => ({
  look: () => `runway look: ${n.title}`, garment: () => `garment: ${n.item.brand} ${n.item.title}, ${n.item.price} €`,
  text: () => `note: ${n.text}`, image: () => "a photo", sketch: () => "a sketch",
  frame: () => `moodboard "${n.name || "untitled"}" with ${kids.map((k) => inWords(k)).join("; ")}`,
  house: () => `the house ${n.page.name}: ${n.page.text}`,
}[n.kind]?.() || (n.card?.text || n.card?.title || JSON.stringify(n.card || {})).slice(0, 400));

export default function App() {
  const [first] = useState(load);
  const [nodes, setNodes] = useState(first?.nodes || []);
  const [edges, setEdges] = useState(first?.edges || []);
  const [name, setName] = useState(first?.name || "");
  const [selected, select] = useState([]);
  const [detail, setDetail] = useState(null);           // {node, slot} or {node, item}
  const [library, setLibrary] = useState(WIDE());
  const [search, setSearch] = useState("");
  const [busy, setBusy] = useState("");
  const [notice, setNotice] = useState(null);
  const [messages, setMessages] = useState([]);
  const [target, setTarget] = useState(null);           // the outfit that "cheaper" refers to
  const [stock, setStock] = useState(null);
  const [boards, setBoards] = useState(null);           // null: menu closed
  const [ghost, setGhost] = useState(null);
  const [past, setPast] = useState([]);
  const canvas = useRef(null), abort = useRef(null), dragged = useRef(false), turn = useRef({});
  const now = useRef({}); now.current = { nodes, edges, target };

  // ---- state --------------------------------------------------------
  const commit = useCallback((before) => setPast((p) => [...p.slice(-40), { nodes: before || now.current.nodes, edges: now.current.edges }]), []);
  const undo = () => setPast((p) => {
    if (!p.length) return p;
    const s = p[p.length - 1]; setNodes(s.nodes); setEdges(s.edges); select([]); setDetail(null);
    return p.slice(0, -1);
  });
  const patch = useCallback((id, fields) => setNodes((ns) => ns.map((n) => (n.id === id ? { ...n, ...(typeof fields === "function" ? fields(n) : fields) } : n))), []);
  const get = (id) => now.current.nodes.find((n) => n.id === id);
  const inset = (withDetail) => ({ l: library && WIDE() ? 330 : 90, r: withDetail && WIDE() ? 430 : 60 });

  /** Puts nodes on the board at once, so that later steps of the same action already see them. */
  const put = (...add) => { now.current.nodes = [...now.current.nodes, ...add]; setNodes((ns) => [...ns, ...add]); return add; };
  const link = (a, b) => {
    if (get(a)?.kind === "outfit" && get(b)?.kind !== "outfit") [a, b] = [b, a];         // threads run into the outfit
    if (a === b || now.current.edges.some((e) => (e.a === a && e.b === b) || (e.a === b && e.b === a))) return;
    const e = { id: uid(), a, b };
    now.current.edges = [...now.current.edges, e]; setEdges((es) => [...es, e]);
  };
  const beside = (id, w, h) => {
    const s = get(id);
    if (s) return freeSpot(now.current.nodes.filter((n) => n.id !== id && n.parent !== id), s.x + widthOf(s) + 110, s.y, w, h);
    const c = canvas.current.centre();
    return freeSpot(now.current.nodes, c.x - w / 2, c.y - 200, w, h);
  };
  const reveal = (ids) => setTimeout(() => {
    const list = now.current.nodes.filter((n) => ids.includes(n.id));
    if (list.length) canvas.current?.show(bounds(list), inset(false));
  }, 60);

  useEffect(() => { try { localStorage.setItem(STORE, JSON.stringify({ nodes: nodes.map(({ busy: _, ...n }) => n), edges, name })); } catch {} }, [nodes, edges, name]);
  useEffect(() => {
    let timer;
    const ask = () => api.shopStatus().then((s) => { setStock(s); if (!s || s.loading) timer = setTimeout(ask, 2000); });
    ask();
    return () => clearTimeout(timer);
  }, []);

  // The first visit opens on a finished example rather than on an empty wall.
  useEffect(() => {
    if (first || !stock?.ready || now.current.nodes.length) return;
    api.looks("", "women").then((l) => {
      if (now.current.nodes.length) return;
      const pick = ["Prada", "Gucci"].map((h) => l.find((x) => x.house === h)).filter(Boolean);
      const f = { id: uid(), kind: "frame", name: "Start here", x: 0, y: 0, w: 430, h: 460 };
      put(f, ...pick.map((x, i) => ({ id: uid(), kind: "look", ...x, w: WIDTH.look, parent: f.id, x: 24 + i * 198, y: 60 })));
      const o = outfitNode({ x: 560, y: 0 });
      put(o); link(f.id, o.id); setTarget(o.id);
      setTimeout(() => { setNodes((ns) => tidy(ns, f.id)); reveal([f.id, o.id]); }, 700);
      setNotice({ text: "The outfit is fitted from the moodboard. Pull another look into it and watch it change." });
    }).catch(() => {});
  }, [stock?.ready]);

  // ---- outfits ------------------------------------------------------
  const outfitNode = (at, fit = {}, more = {}) => ({ id: uid(), kind: "outfit", w: WIDTH.outfit, ...at, fit: { ...NO_FIT, ...fit }, enter: true, ...more });

  /** Fits an outfit again, from what is threaded into it and its own settings. */
  const refit = useCallback(async (id, change = {}) => {
    const o = get(id); if (!o) return null;
    const fit = { ...o.fit, ...change };
    const src = sourcesOf(feeding(now.current.nodes, now.current.edges, id));
    const recipe = src.count ? clean({ looks: src.looks, items: src.items, words: src.words }) : o.recipe;
    if (!recipe) return null;
    const mine = (turn.current[id] = (turn.current[id] || 0) + 1);
    now.current.nodes = now.current.nodes.map((n) => (n.id === id ? { ...n, fit } : n));
    patch(id, { fit, busy: true });
    try {
      const card = src.photos.length ? await api.shopPhotos(src.photos, { ...recipe, ...clean(fit) }) : await api.shopOutfit({ ...recipe, ...clean(fit) });
      if (turn.current[id] !== mine) return null;
      const fine = card.type === "outfit";
      patch(id, { busy: false, key: src.key, error: fine ? null : card.note || "Nothing fits.", ...(fine ? { card, recipe: src.photos.length ? null : recipe } : {}) });
      return fine ? card : null;
    } catch {
      if (turn.current[id] === mine) patch(id, { busy: false, key: src.key, error: src.photos.length ? "Photos cannot be read: the vision model is not running." : "The shop did not answer. Is FashionDealRadar's database in place?" });
      return null;
    }
  }, [patch]);

  // An outfit follows its moodboard: whenever what feeds it changes, it is fitted again.
  useEffect(() => {
    const t = setTimeout(() => {
      for (const o of nodes) {
        if (o.kind !== "outfit") continue;
        const src = sourcesOf(feeding(nodes, edges, o.id));
        if (src.count && src.key !== o.key) refit(o.id);
      }
    }, 350);
    return () => clearTimeout(t);
  }, [nodes, edges, refit]);

  const dressFrom = (ids, at, fit) => {
    const b = bounds(now.current.nodes.filter((n) => ids.includes(n.id)));
    commit();
    const spot = at ? { x: at.x, y: at.y - 60 } : freeSpot(now.current.nodes, b.x + b.w + 110, b.y, WIDTH.outfit, 1000);
    const [o] = put(outfitNode(spot, fit));
    ids.forEach((id) => link(id, o.id));
    setTarget(o.id); select([]); reveal([...ids, o.id]);
  };

  /** An outfit that came from words: its runway look goes on the board too, with a thread. */
  const placeOutfit = (card, anchor, alsoFrom) => {
    commit();
    const r = card.recipe || {};
    const fit = clean({ budget: r.budget ?? null, gender: r.gender, colours: r.colours, without: r.without, mood: r.mood, avoid: r.avoid });
    const start = beside(anchor, WIDTH.outfit + 290, 1000);
    const from = [];
    if (card.reference) {
      const { look, title, image } = card.reference;
      from.push(put({ id: uid(), kind: "look", look, title, image, w: 220, x: start.x, y: start.y + 40, enter: true })[0].id);
    }
    if (alsoFrom) from.push(alsoFrom);
    const [o] = put(outfitNode({ x: start.x + (card.reference ? 310 : 0), y: start.y }, { ...fit, budget: r.budget || null }, { card, recipe: from.length ? null : clean(r) }));
    from.forEach((id) => link(id, o.id));
    o.key = sourcesOf(feeding(now.current.nodes, now.current.edges, o.id)).key;
    patch(o.id, { key: o.key });
    setTarget(o.id); reveal([...from, o.id]);
  };

  const another = async (id) => {
    const look = feeding(now.current.nodes, now.current.edges, id).find((n) => n.kind === "look");
    if (!look) return;
    const label = look.title.split(" — ")[0];
    const list = (await api.looks(`${label} 2020s`, get(id).card?.gender || "").catch(() => [])).concat(await api.looks(label, get(id).card?.gender || "").catch(() => []));
    const seen = new Set([...(look.seen || []), look.look]);
    const next = list.find((l) => !seen.has(l.look)) || list[0];
    if (next) { commit(); patch(look.id, { look: next.look, title: next.title, image: next.image, seen: [...seen] }); }
  };

  // ---- saying things ------------------------------------------------
  const reply = (text, links) => { setMessages((m) => [...m, { role: "ai", text }]); setNotice({ text, links }); };
  const heard = (text) => setMessages((m) => [...m, { role: "user", text }]);

  const shop = async (text, anchor) => {
    setBusy("Looking through the shops");
    try {
      const card = await api.shopAsk(text);
      if (card.type === "outfit" && card.slots.length) {
        placeOutfit(card, anchor);
        reply(`**${card.title}**, ${eur(card.total)}. ${card.note || ""}`, [["Undo", undo]]);
      } else if (card.items?.length) {
        rack(card, anchor);
        reply(`${card.items.length} pieces from ${eur(Math.min(...card.items.map((i) => i.price)))}. ${card.note || ""}`, [["Ask the stylist instead", () => ask(text, anchor)]]);
      } else reply(card.note || "Nothing in stock for that.", [["Ask the stylist instead", () => ask(text, anchor)]]);
    } catch { reply("The shop did not answer. Is FashionDealRadar's database in place?"); }
    finally { setBusy(""); }
  };
  const rack = (card, anchor) => {
    commit();
    const [n] = put({ id: uid(), kind: "rack", card, w: WIDTH.rack, ...beside(anchor, WIDTH.rack, 660), enter: true });
    reveal([n.id]);
  };
  const about = async (key, text) => {
    setBusy("Opening the house");
    try {
      const page = await api.house(key);
      commit();
      const [n] = put({ id: uid(), kind: "house", page, w: WIDTH.house, ...beside(null, WIDTH.house, 900), enter: true });
      reveal([n.id]);
      reply(page.text, [["Ask the stylist for more", () => ask(text, n.id)]]);
    } catch { setBusy(""); return ask(text); }
    setBusy("");
  };

  /** The stylist: a local language model, so this takes a while and can be stopped. */
  const ask = async (text, anchor, about = []) => {
    const list = about.length ? about : anchor && get(anchor) ? [get(anchor)] : [];
    const selection = list.map((n) => ({ type: n.kind, text: inWords(n, now.current.nodes.filter((k) => k.parent === n.id)) }));
    abort.current = new AbortController();
    setBusy("The stylist is thinking"); setNotice(null);
    let prev = anchor && get(anchor) ? anchor : null, started = false;
    const drop = (card) => {
      if (!started) { commit(); started = true; }
      if (card.type === "outfit") return placeOutfit(card, prev);
      const kind = card.type === "shop" ? "rack" : "card", w = kind === "rack" ? WIDTH.rack : CARD_WIDTH[card.type] || 420;
      const [n] = put({ id: uid(), kind, type: card.type, card, w, ...beside(prev, w, 340), enter: true });
      if (prev) link(prev, n.id);
      prev = n.id; reveal([n.id]);
    };
    const says = { search: "Searching the web", kg: "Reading the knowledge graph", style: "Putting looks together", brand: "Writing the brand DNA",
      trend: "Weighing the trend", goes_with: "Checking what goes together", forecast: "Forecasting sales", shop: "Looking through the shops" };
    try {
      let answer = "", failed = false;
      await api.agentStream({ message: text, selection, learn: true, max_steps: 4 }, {
        onStep: (s) => setBusy(says[(s.match(/(\w+)\s*\[/) || [])[1]] || "The stylist is thinking"),
        onCard: drop,
        onFinal: (ev) => { answer = ev.answer; (ev.sources || []).slice(0, 4).forEach((url) => drop({ type: "source", url })); },
        onError: () => { failed = true; },
      }, abort.current.signal);
      if (failed || !answer) reply("The stylist lost the thread. Is Ollama running?");
      else { if (!started || answer.length > 160) drop({ type: "answer", text: answer }); reply(answer); }
    } catch (e) { reply(e.name === "AbortError" ? "Stopped." : "The stylist cannot be reached. Start Ollama with `ollama serve`."); }
    finally { setBusy(""); abort.current = null; }
  };

  const change = async (c) => {
    const id = now.current.target, o = get(id), did = [], fit = {};
    if (c.another) { another(id); return reply("Here is another look.", [["Undo", undo]]); }
    commit();
    const total = totalOf(o.card);
    if (c.factor) { fit.budget = Math.max(100, Math.round((c.factor * total) / 10) * 10); did.push(`budget ${eur(fit.budget)}`); }
    if (c.budget) { fit.budget = c.budget; did.push(`budget ${eur(c.budget)}`); }
    if (c.gender) { fit.gender = c.gender; fit.pins = []; did.push(c.gender === "men" ? "menswear" : "womenswear"); }
    if (c.colours) { fit.colours = c.colours.all ? c.colours : { ...o.fit.colours, ...c.colours }; fit.pins = c.colours.all ? [] : o.fit.pins; did.push(Object.entries(c.colours).map(([s, x]) => (s === "all" ? `everything ${x}` : `${s} in ${x}`)).join(", ")); }
    if (c.without) { fit.without = [...new Set([...o.fit.without, ...c.without])]; did.push(`no ${c.without.join(", ")}`); }
    if (c.mood) { fit.mood = c.mood; did.push(`more ${c.mood}`); }
    if (c.avoid) { fit.avoid = c.avoid; did.push(`less ${c.avoid}`); }
    if (c.swap) {
      const s = o.card?.slots.find((x) => x.slot === c.swap);
      if (!s || s.options.length < 2) return reply(`There are no other ${c.swap} to swap in.`);
      swapIn(id, s, s.options[1]); return reply(`Swapped the ${s.label.toLowerCase()} for ${s.options[1].brand}.`, [["Undo", undo]]);
    }
    setBusy("Fitting");
    const card = await refit(id, fit);
    setBusy("");
    reply(card ? `Changed: ${did.join(", ")}. Now ${eur(card.total)}. ${card.note || ""}` : "Nothing in stock fits that.", [["Undo", undo]]);
  };

  const say = async (text, fresh) => {
    heard(text); setNotice(null);
    const current = !fresh && !!get(now.current.target)?.card;
    setBusy("One moment");
    const to = await api.route(text, current).catch(() => ({ to: "ask" }));
    if (to.to === "refine") { setBusy(""); return change(to.change); }
    if (to.to === "house") return about(to.house, text);
    if (to.to === "shop") return shop(text);
    return ask(text, selected[0]);
  };

  // ---- pictures -----------------------------------------------------
  /** Pins something to the moodboard in use: the selected one, else the latest, else a new one. */
  const pin = (payload) => {
    commit();
    const frames = now.current.nodes.filter((n) => n.kind === "frame");
    let f = frames.find((n) => selected.includes(n.id)) || frames[frames.length - 1];
    if (!f) [f] = put({ id: uid(), kind: "frame", name: "", w: 430, h: 460, ...beside(null, 430, 460) });
    const kids = now.current.nodes.filter((n) => n.parent === f.id);
    put({ id: uid(), ...payload, w: WIDTH[payload.kind] || 180, parent: f.id, enter: true, x: f.x + 24, y: kids.length ? bounds(kids).y + bounds(kids).h + 18 : f.y + 60 });
    setTimeout(() => setNodes((ns) => tidy(ns, f.id)), 40);
    setTimeout(() => setNodes((ns) => tidy(ns, f.id)), 600);                // again once the picture has its real height
    if (now.current.nodes.length <= 2) reveal([f.id]);
  };
  const pull = (e, payload) => {
    if (e.button) return;
    dragged.current = false;
    const sx = e.clientX, sy = e.clientY;
    e.stopPropagation();
    const move = (ev) => {
      if (!dragged.current && Math.hypot(ev.clientX - sx, ev.clientY - sy) < 6) return;
      dragged.current = true; setGhost({ payload, x: ev.clientX, y: ev.clientY });
    };
    const up = (ev) => {
      window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); window.removeEventListener("pointercancel", up);
      setGhost(null);
      if (!dragged.current) return;
      setTimeout(() => { dragged.current = false; }, 0);
      const over = document.elementFromPoint?.(ev.clientX, ev.clientY);
      if (ev.type === "pointercancel" || (over && !over.closest(".canvas"))) return;
      drop(payload, canvas.current.world(ev.clientX, ev.clientY));
    };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up); window.addEventListener("pointercancel", up);
  };
  const drop = (payload, at) => {
    commit();
    const w = WIDTH[payload.kind] || 180, f = frameAt(now.current.nodes, at.x, at.y);
    put({ id: uid(), ...payload, w, x: at.x - w / 2, y: at.y - 100, parent: f?.id || null, enter: true });
    if (f) setTimeout(() => setNodes((ns) => hug(ns, f.id)), 80);
  };
  const addPhoto = async (file, at) => {
    try {
      const payload = { kind: "image", src: await shrink(file) };
      if (at) drop(payload, at); else pin(payload);
    } catch { reply("That file is not a picture."); }
  };
  const review = async (n, src, occasion) => {
    setBusy("Looking at the picture");
    try {
      const res = await api.analyzeDataUrl(src, occasion);
      commit();
      const [c] = put({ id: uid(), kind: "card", type: res.card.type, card: res.card, w: 420, ...beside(n.id, 420, 420), enter: true });
      link(n.id, c.id); reveal([n.id, c.id]); reply("The review is on the board.");
    } catch { reply("The picture could not be reviewed: the vision model is not running."); }
    finally { setBusy(""); }
  };

  // ---- one garment --------------------------------------------------
  const swapIn = (id, slot, item) => {
    const o = get(id);
    const same = new Set(slot.options.map((x) => x.id));
    patch(id, { card: { ...o.card, slots: o.card.slots.map((s) => (s === slot ? { ...s, options: [item, ...s.options.filter((x) => x.id !== item.id)] } : s)) },
      fit: { ...o.fit, pins: [...o.fit.pins.filter((p) => !same.has(p)), item.id] } });
  };
  const opened = useMemo(() => {
    const n = detail && nodes.find((x) => x.id === detail.node);
    if (!n) return null;
    if (detail.slot) { const s = n.card?.slots.find((x) => x.slot + x.label === detail.slot); return s && { n, slot: s, item: s.options[0] }; }
    const item = n.item || n.card?.items?.find((i) => i.id === detail.item);
    return item && { n, item };
  }, [detail, nodes]);
  const vote = (item, value) => {
    api.shopVote(item.id, value).catch(() => {});
    const mark = (i) => (i.id === item.id ? { ...i, vote: value } : i);
    setNodes((ns) => ns.map((n) => (n.kind === "garment" ? { ...n, item: mark(n.item) }
      : n.card?.items ? { ...n, card: { ...n.card, items: n.card.items.map(mark) } }
        : n.card?.slots ? { ...n, card: { ...n.card, slots: n.card.slots.map((s) => ({ ...s, options: s.options.map(mark) })) } } : n)));
  };
  const act = async (what, item, anchor = detail?.node) => {
    if (what === "around") {
      commit();
      const own = get(anchor)?.kind === "garment" ? get(anchor) : put({ id: uid(), kind: "garment", item, w: 200, ...beside(anchor, 200, 320), enter: true })[0];
      setDetail(null);
      return dressFrom([own.id], null, { gender: get(anchor)?.card?.gender || null });
    }
    setBusy("Looking through the shops");
    try {
      const card = await api.shopSimilar(item.id, what === "cheaper");
      if (card.items.length) { setDetail(null); rack(card, anchor); } else reply("Nothing close enough in stock.");
    } catch { reply("The shop did not answer."); }
    finally { setBusy(""); }
  };

  // ---- the board as a whole -----------------------------------------
  const remove = (ids) => {
    commit();
    const gone = new Set([...ids, ...now.current.nodes.filter((n) => ids.includes(n.parent)).map((n) => n.id)]);
    setNodes((ns) => ns.filter((n) => !gone.has(n.id))); setEdges((es) => es.filter((e) => !gone.has(e.a) && !gone.has(e.b)));
    select([]); if (gone.has(detail?.node)) setDetail(null); if (gone.has(target)) setTarget(null);
  };
  const group = (ids) => {
    commit();
    const b = bounds(now.current.nodes.filter((n) => ids.includes(n.id)));
    const f = { id: uid(), kind: "frame", name: "", x: b.x - 24, y: b.y - 60, w: b.w + 48, h: b.h + 84 };
    setNodes((ns) => [f, ...ns.map((n) => (ids.includes(n.id) ? { ...n, parent: f.id } : n))]); select([f.id]);
  };
  const place = (kind, more) => {
    commit();
    const w = WIDTH[kind], h = more.h || 200;
    const [n] = put({ id: uid(), kind, w, ...beside(null, w, h), enter: true, ...more });
    select([n.id]); if (kind === "frame") reveal([n.id]);
  };
  const save = async () => {
    const title = name.trim() || `Board ${new Date().toLocaleDateString("en-GB")}`;
    setName(title);
    try { await api.saveBoard(title, { nodes: nodes.map(({ busy: _, ...n }) => n), edges, name: title }); reply(`Saved as “${title}”.`); if (boards) openBoards(); }
    catch { reply("The board could not be saved: the backend did not answer."); }
  };
  const openBoards = () => api.listBoards().then(setBoards).catch(() => setBoards([]));
  const openBoard = async (id) => {
    try {
      const d = await api.getBoard(id), s = migrate(d.state);
      commit(); setNodes(s.nodes); setEdges(s.edges); setName(s.name || d.name || ""); setTarget(null); select([]); setDetail(null); setBoards(null);
      setTimeout(() => canvas.current.fit(inset()), 120);
    } catch { reply("That board could not be opened."); }
  };
  const fresh = () => { commit(); setNodes([]); setEdges([]); setName(""); setTarget(null); setDetail(null); setBoards(null); setNotice({ text: "A clean board.", links: [["Undo", undo]] }); };

  useEffect(() => {
    const key = (e) => {
      const typing = e.target.closest?.("input, textarea");
      if (e.key === "Escape") { setDetail(null); select([]); setBoards(null); }
      if (typing) return;
      if ((e.metaKey || e.ctrlKey) && e.key === "z") { e.preventDefault(); undo(); }
      if ((e.key === "Delete" || e.key === "Backspace") && selected.length) { e.preventDefault(); remove(selected); }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  const actions = (sel) => {
    const ids = sel.map((n) => n.id), n = sel[0], kids = nodes.filter((k) => k.parent === n.id);
    const del = ["Delete", () => remove(ids), "danger"];
    if (sel.length > 1) return [["Dress me from these", () => dressFrom(ids), "primary"], ["Make a moodboard", () => group(ids)], ["Ask the stylist", () => { heard("How do these work together?"); ask("How do these work together as one direction? Be specific.", n.id, sel); }], del];
    const talk = (label, text) => [label, () => { heard(text); ask(text, n.id); }];
    const by = {
      frame: () => (kids.length ? [["Dress me from this", () => dressFrom(ids), "primary"], ["Tidy up", () => { commit(); setNodes((ns) => tidy(ns, n.id)); }], talk("Ask the stylist", "Describe the mood of this board and what would complete it.")] : []),
      look: () => [["Dress me like this", () => dressFrom(ids), "primary"], ["More like it", () => { setSearch(n.title.split(" — ")[0] + " " + (n.title.match(/\d{4}/) || [""])[0]); setLibrary(true); }], ["About the house", () => about(n.title.split(" — ")[0], `Tell me about ${n.title.split(" — ")[0]}`)]],
      garment: () => [["Build an outfit", () => dressFrom(ids), "primary"], ["Details", () => setDetail({ node: n.id })], ["More like it", () => act("similar", n.item, n.id)], ["For less", () => act("cheaper", n.item, n.id)]],
      image: () => [["Dress me like this", () => dressFrom(ids), "primary"], ["Review the look", () => review(n, n.src)]],
      text: () => (n.text.trim() ? [["Dress me from this", () => dressFrom(ids), "primary"], talk("Ask the stylist", n.text.trim())] : []),
      sketch: () => [["Read the silhouette", () => review(n, sketchImage(n), "hand-drawn silhouette sketch"), "primary"], ["Clear", () => { commit(); patch(n.id, { strokes: [] }); }]],
      outfit: () => [["Change it in words", () => { setTarget(n.id); document.querySelector(".ask .field input")?.focus(); }], talk("Ask the stylist why it works", "Why does this outfit work, and what would you change?")],
    }[n.kind];
    return [...(by ? by() : [talk("Ask further", "Expand on this and suggest a next step.")]), del];
  };

  const on = { patch, refit, another, pull, pin, say, ask, shop: (t) => { heard(t); shop(t); }, pulled: () => dragged.current,
    detail: (d) => { setDetail(d); const n = get(d.node); if (n && WIDE()) canvas.current.peek(bounds([n]), inset(true)); },
    pieces: async (id, { pieces, title }) => { setBusy("Looking through the shops"); try { const card = await api.shopOutfit({ pieces, title }); if (card.slots?.length) placeOutfit(card, id); else reply(card.note || "None of these are in stock."); } catch { reply("The shop did not answer."); } finally { setBusy(""); } } };
  const aim = nodes.find((n) => n.id === target);

  return (
    <div className="app" data-library={library} data-detail={!!opened}>
      <Canvas ref={canvas} {...{ nodes, edges, selected, select, setNodes, commit, on, link: (a, b) => { commit(); link(a, b); }, dressFrom, actions, detail }}
        unlink={(id) => { commit(); setEdges((es) => es.filter((e) => e.id !== id)); }} dropFile={addPhoto} edge={library && WIDE() ? 310 : 0} />

      <header className="top">
        <h1>Fashion<em>Graph</em></h1>
        <input className="board-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="Untitled board" aria-label="Board name" />
        <nav>
          <button className="btn" onClick={save}>Save</button>
          <button className="btn" aria-expanded={!!boards} onClick={() => (boards ? setBoards(null) : openBoards())}>Boards</button>
          <button className="btn" onClick={undo} disabled={!past.length}>Undo</button>
        </nav>
        {boards && (
          <div className="menu">
            <button onClick={fresh}>New board</button>
            {boards.map((b) => <button key={b.id} onClick={() => openBoard(b.id)}>{b.name}</button>)}
            {!boards.length && <p>Saved boards appear here.</p>}
          </div>
        )}
        <p className="stock">{stock?.ready ? `${stock.items.toLocaleString("en")} pieces in ${stock.shops} shops, prices of ${day(stock.as_of)}` : stock ? "Opening the shops…" : "Backend offline"}</p>
      </header>

      <div className="tools" role="toolbar" aria-label="Add to the board">
        <button aria-pressed={library} onClick={() => setLibrary(!library)}>Runway</button>
        <button onClick={() => place("frame", { name: "", w: 430, h: 460 })}>Moodboard</button>
        <button onClick={() => place("text", { text: "", editing: true })}>Note</button>
        <button onClick={() => place("sketch", { strokes: [] })}>Sketch</button>
      </div>
      {library && <Library on={on} search={search} setSearch={setSearch} close={() => setLibrary(false)} />}

      {!nodes.length && !library && <p className="blank">Open the runway, or say what you want to wear.</p>}
      <AskBar onSay={say} onPhoto={addPhoto} busy={busy} notice={notice} messages={messages}
        stop={abort.current ? () => abort.current?.abort() : null} target={aim?.card ? aim.card.title : ""} dropTarget={() => setTarget(null)} />
      <div className="zoom">
        <button onClick={() => canvas.current.zoomAt(1 / 1.25)} aria-label="Zoom out">−</button>
        <button onClick={() => canvas.current.fit(inset(!!opened))}>Show all</button>
        <button onClick={() => canvas.current.zoomAt(1.25)} aria-label="Zoom in">+</button>
      </div>

      {opened && <Detail key={detail.node + (detail.slot || detail.item)} item={opened.item} label={opened.slot?.label || ""} options={opened.slot?.options} on={on} close={() => setDetail(null)}
        choose={(o) => { commit(); swapIn(opened.n.id, opened.slot, o); setTarget(opened.n.id); }} vote={vote} act={act} />}
      {ghost && <div className="ghost-drag" style={{ left: ghost.x, top: ghost.y }}>{ghost.payload.kind === "look" ? <img src={api.assetUrl(ghost.payload.image)} alt="" /> : <GarmentPhoto item={ghost.payload.item} />}</div>}
    </div>
  );
}
