import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Canvas from "./Canvas.jsx";
import { AskBar, Detail, Dock, Inspire } from "./panels.jsx";
import { Consult, Profile } from "./person.jsx";
import { GarmentPhoto, PAPERS, totalOf } from "./nodes.jsx";
import { ratioOf, srcOf } from "./picture.jsx";
import { picture } from "./export.js";
import { CARD_WIDTH } from "./cards.jsx";
import * as api from "./api.js";
import { FREE, NO_FIT, PICTURE, WIDTH, bounds, brief, clean, collage, coloursOf, editorial, paperFor, day, eur, feeding, frameAt, freeSpot, grid, heightOf, keep, migrate, readable, recall, roomIn, snip, sourcesOf, tint, uid, widthOf } from "./board.js";

/** A stylist's card in a line, for the stylist itself: what it already knows from the board. */
const cardLine = (c = {}) => ({
  trend: () => `trend "${c.topic || ""}" ${c.score ?? ""}/100: ${c.verdict || ""}. For: ${(c.evidence_for || []).slice(0, 3).join("; ")}. Against: ${(c.evidence_against || []).slice(0, 2).join("; ")}`,
  lineage: () => `${c.entity} in the knowledge graph: ${Object.entries(c.by_relation || {}).slice(0, 4).map(([r, t]) => `${r} ${t.slice(0, 3).join(", ")}`).join("; ")}`,
  style: () => `styling "${c.title || ""}": ${(c.outfits || []).map((o) => o.name).join("; ")}`,
  brand_dna: () => `brand ${c.name || ""}: ${c.aesthetic || ""}`,
  answer: () => c.text,
}[c.type]?.() || c.text || c.title || "").replace(/\s+/g, " ").slice(0, 300);

const STORE = "fg_canvas_v5", OLDER = ["fg_canvas_v4", "fg_canvas_v3"];
const WIDE = () => window.innerWidth > 900;

async function load() {
  for (const key of [STORE, ...OLDER]) {
    const s = await recall(key);
    if (s?.nodes?.length) return { ...migrate(s), id: s.id || "" };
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

const boardKey = () => `board-${Date.now().toString(36)}`;
const AGO = (iso) => (iso ? (Date.now() - new Date(iso).getTime()) / 864e5 : 0);
/** What makes a board picture heavy: pictures kept inline as data URLs. They go to the server as files. */
const INLINE = ["src", "cut"];
const BRAND_WORDS = /\b(build|create|start|launch|found|make)\b.*\b(brand|label|house)\b|\b(созда|запуст|придума|основа)\w*\b.*\b(бренд|марк|дом)/i;

/** A node in words, for the stylist. */
const inWords = (n, kids = []) => ({
  look: () => `runway look: ${n.title}`, colour: () => `the colour ${n.hex}`, garment: () => `garment: ${n.item.brand} ${n.item.title}, ${n.item.price} €`,
  text: () => `note: ${n.text}`, image: () => `a picture: ${n.title || "untitled"}`, sketch: () => "a sketch",
  frame: () => `moodboard "${n.name || "untitled"}" with ${kids.map((k) => inWords(k)).join("; ")}`,
  house: () => `the house ${n.page.name}: ${n.page.text}`,
  outfit: () => n.card ? `outfit "${n.card.title}", ${Math.round(n.card.total || 0)} €: ${(n.card.slots || []).map((s) => `${s.label} ${s.options[0]?.brand || ""}`).join(", ")}${n.fit?.mood ? `; leaning ${n.fit.mood}` : ""}` : "an outfit being fitted",
  rack: () => `shop rack "${n.card?.title || ""}" with ${n.card?.items?.length || 0} pieces`,
}[n.kind]?.() || cardLine(n.card) || JSON.stringify(n.card || {}).slice(0, 300));
const KIND_WORD = { frame: "moodboard", outfit: "outfit", rack: "shop rack", house: "house page" };

export default function App() {
  const [first, setFirst] = useState();                 // what was on the wall last time; undefined until it is read
  const [nodes, setNodes] = useState([]);
  const [edges, setEdges] = useState([]);
  const [name, setName] = useState("");
  const [selected, select] = useState([]);
  const [detail, setDetail] = useState(null);           // {node, slot} or {node, item}
  const [library, setLibrary] = useState(WIDE());
  const [search, setSearch] = useState("");
  const [busy, setBusy] = useState("");
  const [notice, setNotice] = useState(null);
  const [messages, setMessages] = useState([]);
  const [target, setTarget] = useState(null);           // the outfit that "cheaper" refers to
  const [stock, setStock] = useState(null);
  const [profile, setProfile] = useState(null);         // sizes, budget, who they dress for
  const [person, setPerson] = useState(false);          // the profile panel is open
  const [consulting, setConsulting] = useState(false);
  const [votes, setVotes] = useState(0);
  const [health, setHealth] = useState(null);
  const [boardId, setBoardId] = useState("");
  const [saved, setSaved] = useState("");               // what the autosave last did
  const [cursor, setCursor] = useState(null);           // where the stylist is on the wall, and what it is doing
  const [boards, setBoards] = useState(null);           // null: menu closed
  const [ghost, setGhost] = useState(null);
  const [cutting, setCutting] = useState(null);         // {id, mode}: the scissors are out
  const [past, setPast] = useState([]);
  const canvas = useRef(null), abort = useRef(null), dragged = useRef(false), turn = useRef({});
  const now = useRef({}); now.current = { nodes, edges, target, profile };
  const run = useRef(null);                             // the stylist's run in progress, so Stop reaches the backend

  // ---- state --------------------------------------------------------
  const commit = useCallback((before) => {
    const was = { nodes: before || now.current.nodes, edges: now.current.edges };      // read now: the action that follows changes it
    setPast((p) => [...p.slice(-40), was]);
  }, []);
  const undo = () => setPast((p) => {
    if (!p.length) return p;
    const s = p[p.length - 1]; setNodes(s.nodes); setEdges(s.edges); select([]); setDetail(null);
    return p.slice(0, -1);
  });
  const patch = useCallback((id, fields) => setNodes((ns) => ns.map((n) => (n.id === id ? { ...n, ...(typeof fields === "function" ? fields(n) : fields) } : n))), []);
  const get = (id) => now.current.nodes.find((n) => n.id === id);
  const inset = (withDetail) => ({ l: library && WIDE() ? 430 : 110, r: withDetail && WIDE() ? 430 : 60 });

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

  useEffect(() => { load().then((s) => { if (s) { setNodes(s.nodes); setEdges(s.edges); setName(s.name); setBoardId(s.id || boardKey()); } else setBoardId(boardKey()); setFirst(s); }); }, []);
  const snapshot = () => ({ id: boardId, nodes: now.current.nodes.map(({ busy: _, enter: __, editing: ___, working: ____, error: _____, ...n }) => n), edges: now.current.edges, name });
  useEffect(() => {
    if (first === undefined) return;
    const t = setTimeout(() => keep(STORE, snapshot()), 400);
    return () => clearTimeout(t);
  }, [nodes, edges, name, first]);
  // The board is also kept on the server a few seconds after every change, so it survives the browser and
  // shows up under Boards. Pictures pasted in (data URLs) are uploaded once and replaced by their address.
  useEffect(() => {
    if (first === undefined || !boardId || !nodes.length) return;
    const t = setTimeout(async () => {
      setSaved("Saving…");
      try {
        for (const n of now.current.nodes) {
          for (const f of INLINE) {
            if (typeof n[f] === "string" && n[f].startsWith("data:image")) {
              const url = await api.upload(n[f]);
              patch(n.id, { [f]: url }); now.current.nodes = now.current.nodes.map((m) => (m.id === n.id ? { ...m, [f]: url } : m));
            }
          }
        }
        const title = name.trim() || "Untitled board";
        await api.saveBoard(title, { ...snapshot(), name: title }, boardId);
        setSaved(`Saved ${new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}`);
      } catch { setSaved("Not saved on the server"); }
    }, 4000);
    return () => clearTimeout(t);
  }, [nodes, edges, name, first, boardId]);
  // Who is using it, and what is running behind the board.
  useEffect(() => {
    api.getProfile().then((p) => p && setProfile(p));
    api.tasteStatus().then((t) => setVotes(t.votes || 0));
    let timer;
    const check = () => api.health().then((h) => { setHealth(h); timer = setTimeout(check, h ? 30000 : 8000); });
    check();
    return () => clearTimeout(timer);
  }, []);
  useEffect(() => {
    let timer;
    const ask = () => api.shopStatus().then((s) => { setStock(s); if (!s || s.loading) timer = setTimeout(ask, 2000); });
    ask();
    return () => clearTimeout(timer);
  }, []);

  // The first visit opens on a finished example rather than on an empty wall.
  useEffect(() => {
    if (first !== null || !stock?.ready || now.current.nodes.length) return;
    api.looks("", "women").then((l) => {
      if (now.current.nodes.length) return;
      const [a, b] = ["Prada", "Hermès"].map((h) => l.find((x) => x.house === h) || l[0]);
      const f = { id: uid(), kind: "frame", name: "Start here", x: 0, y: 0, w: 780, h: 640, paper: "bone" };
      const of = (more) => ({ id: uid(), parent: f.id, ...more });
      const chips = ["#b98a52", "#7a2a22", "#d3b45a", "#8fb0c4"].map((hex, i) => of({ kind: "colour", hex, x: 30 + i * 78, y: 500 + (i % 2) * 8, rot: i % 2 ? 2 : -2 }));
      put(f,
        of({ kind: "look", ...a, x: 262, y: 104, w: 312, rot: -2, edge: "torn", ratio: 1.5 }),
        of({ kind: "look", ...b, x: 556, y: 296, w: 196, rot: 4, edge: "tape", ratio: 1.5 }),
        of({ kind: "look", ...b, x: 40, y: 258, w: 232, rot: 3, edge: "paper", crop: { x: .22, y: .16, w: .56, h: .34 }, ratio: .91 }),
        of({ kind: "look", ...a, x: 560, y: 70, w: 165, rot: -5, edge: "paper", crop: { x: .2, y: .42, w: .36, h: .22 }, ratio: .92 }),
        ...chips, of({ kind: "text", text: "soft armour", style: "headline", size: 60, x: 32, y: 84, w: 215 }));
      const o = outfitNode({ x: 900, y: 0 });
      put(o); link(f.id, o.id); setTarget(o.id); reveal([f.id, o.id]);
      setNotice({ text: "This is a moodboard, and the outfit follows it. Move, cut, layer, or throw everything out and pin your own." });
    }).catch(() => {});
  }, [stock?.ready, first]);

  // ---- outfits ------------------------------------------------------
  /** A new outfit starts from the person's usual budget and the clothes they wear. */
  const base = () => ({ ...NO_FIT, budget: Number(now.current.profile?.budget) || NO_FIT.budget, gender: now.current.profile?.gender || null });
  const outfitNode = (at, fit = {}, more = {}) => ({ id: uid(), kind: "outfit", w: WIDTH.outfit, ...at, fit: { ...base(), ...fit }, enter: true, ...more });

  /** Fits an outfit again, from what is threaded into it and its own settings. */
  const refit = useCallback(async (id, change = {}) => {
    const o = get(id); if (!o) return null;
    const fit = { ...o.fit, ...change };
    const src = sourcesOf(feeding(now.current.nodes, now.current.edges, id));
    const recipe = src.count ? clean(src.recipe) : o.recipe;
    if (!recipe) return null;
    const mine = (turn.current[id] = (turn.current[id] || 0) + 1);
    now.current.nodes = now.current.nodes.map((n) => (n.id === id ? { ...n, fit } : n));
    patch(id, { fit, busy: true });
    try {
      const card = src.photos.length ? await api.shopPhotos(src.photos, { ...recipe, ...clean(fit) }) : await api.shopOutfit({ ...recipe, ...clean(fit) });
      if (turn.current[id] !== mine) return null;
      const fine = card.type === "outfit";
      if (card.roles) src.photos.forEach((p, i) => p.role === "auto" && card.roles[i] && patch(p.id, { role: card.roles[i] }));
      patch(id, { busy: false, key: src.key, error: fine ? null : card.note || "Nothing fits.", ...(fine ? { card, recipe: src.photos.length ? null : recipe } : {}) });
      return fine ? card : null;
    } catch {
      if (turn.current[id] === mine) patch(id, { busy: false, key: src.key, error: "The shop did not answer. Is FashionDealRadar's database in place?" });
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

  /** The addresses of a thing's pictures, so the stylist can look at them (pasted pictures go once they are uploaded). */
  const picturesOf = (n, kids = []) => {
    const one = (k) => (k.kind === "look" ? k.image : k.kind === "garment" ? k.item?.image : k.kind === "image" ? k.cut || k.src : null);
    const list = n.kind === "frame" ? kids.map(one) : n.kind === "outfit" ? (n.card?.slots || []).map((s) => s.options[0]?.image) : [one(n)];
    return list.filter((x) => typeof x === "string" && x && !x.startsWith("data:")).slice(0, 6);
  };
  /** Everything on the wall, numbered, so the stylist can read it, look at it and act on it ("link #2 > #5"). */
  const boardList = () => {
    const all = now.current.nodes, items = [], ids = {}, refOf = {};
    for (const n of all) {
      if (n.parent || n.card?.type === "source") continue;
      const ref = String(items.length + 1), kids = all.filter((k) => k.parent === n.id);
      ids[ref] = n.id; refOf[n.id] = ref;
      const item = { ref, kind: n.kind === "card" ? `${n.card?.type || "answer"} card` : KIND_WORD[n.kind] || n.kind,
        text: inWords(n, kids).slice(0, 320), images: picturesOf(n, kids), selected: selected.includes(n.id) || selected.some((id) => get(id)?.parent === n.id) };
      if (n.kind === "outfit" && n.card) {
        item.total = n.card.total;
        item.size_off = (n.card.slots || []).filter((sl) => sl.options[0]?.size_ok === false).length;
      }
      items.push(item);
    }
    for (const item of items) {                           // which outfits a moodboard feeds
      const n = get(ids[item.ref]);
      if (n?.kind === "frame") item.feeds = now.current.edges.filter((e) => e.a === n.id && get(e.b)?.kind === "outfit").map((e) => refOf[e.b]).filter(Boolean);
    }
    return { items: items.slice(-30), ids };
  };

  /** The stylist on the wall: a cursor that goes to what it works on and says what it is doing there. */
  const cursorAt = (id, text) => {
    const n = get(id);
    if (n) { const b = bounds([n]); setCursor({ x: b.x + b.w - 30, y: b.y + 10, text, on: true }); }
    else setCursor((c) => ({ ...(c || canvas.current?.centre() || { x: 0, y: 0 }), text, on: true }));
  };
  const visit = (id, text) => {
    const n = get(id); if (!n) return;
    if (text) cursorAt(id, text);
    patch(id, { working: true }); canvas.current?.peek(bounds([n]), inset(false));
    setTimeout(() => patch(id, { working: false }), 1800);
  };
  const noteOn = (id, text) => {
    const n = get(id); if (!n) return null;
    const f = n.kind === "frame" ? n : n.parent ? get(n.parent) : null, w = 250;
    if (f) return put({ id: uid(), kind: "text", text, style: "clipping", w, parent: f.id, rot: -1.5, ...roomIn(now.current.nodes, f, w, 90), enter: true })[0];
    const [t] = put({ id: uid(), kind: "text", text, style: "clipping", w, ...beside(id, w, 90), enter: true });
    if (n.kind === "outfit") link(t.id, id);                        // a note threaded into an outfit leans it
    return t;
  };
  /** Pins pictures on a moodboard: the ones the stylist chose (and checked against the board), else the first found. */
  const pinOn = async (id, q, count = 2, chosen) => {
    const n = get(id), f = n?.kind === "frame" ? n : n?.parent ? get(n.parent) : null;
    if (!f) return;
    const pictures = Array.isArray(chosen) ? chosen : ((await api.inspire(q).catch(() => ({}))).pictures || []);
    for (const { fit: _, ...p } of pictures.filter((x) => x.kind === "image" || x.kind === "look").slice(0, count)) {
      const w = 190, ratio = p.w0 && p.h0 ? p.h0 / p.w0 : p.kind === "look" ? 1.5 : 1.25;
      put({ id: uid(), ...p, w, ratio, role: "mood", edge: "paper", rot: (Math.random() - .5) * 6, parent: f.id, ...roomIn(now.current.nodes, f, w, w * ratio), enter: true });
    }
    visit(f.id);
  };
  /** A new moodboard from what the stylist gathered for a brief: runway looks, associative pictures, words, colours,
   *  then laid out by hand. */
  const buildBoard = async (a) => {
    const pics = (a.pictures || []).filter((p) => p.kind === "look" || p.kind === "image");
    if (!pics.length) return null;
    const W = pics.length > 13 ? 1500 : pics.length > 8 ? 1280 : 980, H = pics.length > 13 ? 1080 : pics.length > 8 ? 940 : pics.length > 7 ? 860 : 760;
    const [f] = put({ id: uid(), kind: "frame", name: "", w: W, h: H, paper: PAPERS[a.paper] ? a.paper : "white", ...beside(null, W, H), enter: true });
    visit(f.id, "A new board");
    for (const { fit: _, ...p } of pics) {
      const ratio = p.w0 && p.h0 ? p.h0 / p.w0 : p.kind === "look" ? 1.5 : 1.25;
      put({ id: uid(), ...p, w: 200, ratio, ...(p.kind === "look" ? {} : { role: "mood" }), parent: f.id, x: f.x + 40, y: f.y + 90, enter: true });
    }
    for (const t of a.words || []) put({ id: uid(), kind: "text", text: t, style: "clipping", w: 240, parent: f.id, x: f.x, y: f.y, enter: true });
    for (const hex of (a.palette || []).slice(0, 4)) put({ id: uid(), kind: "colour", hex, w: 72, parent: f.id, x: f.x, y: f.y, enter: true });
    await artDirect(f.id, { title: a.title || "", paper: a.paper || "" });
    setTarget(null);
    return f.id;
  };
  /** One slot of an outfit swapped for a piece found in the shop ("black leather boots"); the piece is pinned. */
  const swapSlot = async (id, slot, query) => {
    const o = get(id); if (!o?.card) return false;
    const gender = o.card.gender || now.current.profile?.gender || "";
    const card = await api.shopAsk(`${query} ${gender === "men" ? "men" : gender === "women" ? "women" : ""}`.trim()).catch(() => null);
    const item = card?.items?.find((i) => i.slot === slot) || card?.items?.[0];
    if (!item) { reply(`Nothing in stock for “${query}”.`); return false; }
    commit();
    const cur = get(id), slots = cur.card.slots || [], at = slots.find((x) => x.slot === (item.slot || slot));
    const label = at?.label || { outer: "Outerwear", top: "Top", bottom: "Bottom", dress: "Dress", shoes: "Shoes", bag: "Bag", hat: "Hat" }[item.slot || slot] || "Piece";
    const next = at ? slots.map((x) => (x === at ? { ...x, options: [item, ...x.options.filter((o2) => o2.id !== item.id)] } : x))
      : [...slots, { slot: item.slot || slot, label, kept: false, options: [item] }];
    const same = new Set((at?.options || []).map((x) => x.id));
    patch(id, { card: { ...cur.card, slots: next, total: next.reduce((t, x) => t + (x.options[0]?.price || 0), 0) },
      fit: { ...cur.fit, pins: [...(cur.fit?.pins || []).filter((pp) => !same.has(pp)), item.id] } });
    visit(id, `${label}: ${item.brand}`);
    return item;
  };
  /** The stylist lays a moodboard out by hand, step by step: the paper, a leading picture with a torn edge, the others
   *  overlapping at angles with tape and white borders, one figure cut out and laid on top, a detail cropped close,
   *  the colours pulled out as chips, a headline. Every step is one Undo away (the whole layout is one step). */
  const artDirect = async (fid, { title = "", paper = "" } = {}) => {
    let f = get(fid); if (!f) return;
    const pause = (ms = 340) => new Promise((r) => setTimeout(r, ms));
    const step = async (id, text, ms) => { visit(id, text); await pause(ms); };
    const kids = () => now.current.nodes.filter((n) => n.parent === fid);
    const pics = kids().filter((k) => PICTURE.has(k.kind));
    if (!pics.length) { reply("There are no pictures on this board to lay out yet."); return; }
    commit();
    const W = Math.max(f.w, pics.length > 13 ? 1500 : pics.length > 8 ? 1280 : 980), H = Math.max(f.h, pics.length > 13 ? 1080 : pics.length > 8 ? 940 : pics.length > 6 ? 840 : 740);
    f = { ...f, w: W, h: H };
    await step(fid, "Looking at the pictures");
    // the colours of the board, and the paper they sit best on
    const found = (await Promise.all(pics.slice(0, 5).map((p) => (p.colours?.length ? Promise.resolve(p.colours.slice(0, 3)) : Promise.race([coloursOf(srcOf(p), 3), pause(2500).then(() => [])]).catch(() => []))))).flat();
    const palette = [...new Set(found)].slice(0, 5);
    const paperId = PAPERS[paper] ? paper : paperFor(palette);
    patch(fid, { w: W, h: H, paper: paperId });
    await step(fid, `Laying it on ${paperId} paper`);
    // one picture leads, the others overlap it
    const hero = [...pics].sort((a, b) => (b.w || 0) - (a.w || 0) || (b.kind === "look") - (a.kind === "look"))[0];
    const order = [hero, ...pics.filter((p) => p !== hero)];
    const at = editorial(f, order);
    const words = { torn: "Tearing the edge", tape: "Taping it down", paper: "A white border", none: "Placing it" };
    for (const [i, k] of order.entries()) {
      patch(k.id, { ...at[k.id], enter: false });
      await step(k.id, i === 0 ? "The lead picture" : words[at[k.id].edge], order.length > 6 ? 200 : 300);
    }
    const lead = { ...hero, ...at[hero.id] }, leadH = lead.w * (heightOf(hero) / widthOf(hero));
    // a figure cut out and laid over the others
    const cand = order.find((k) => k !== hero && (k.kind === "look" || k.kind === "image") && !k.cut && !k.crop);
    let cutId = null;
    if (cand) {
      await step(cand.id, "Cutting out the figure", 120);
      const cut = await api.cutOut(cand.kind === "look" ? api.assetUrl(cand.image) : cand.src).catch(() => null);
      if (cut) {
        const w = Math.min(lead.w * .62, f.w * .26);
        patch(cand.id, { cut, whole: cand.whole || { crop: cand.crop, clip: cand.clip, ratio: cand.ratio }, crop: undefined, clip: undefined, ratio: undefined,
          edge: "none", rot: 0, w, x: lead.x + lead.w * .66, y: lead.y + leadH * .18 });
        cutId = cand.id;
        await step(cand.id, "Laid it over the top");
      }
    }
    // a detail of the leading picture, cropped close
    let cropId = null;
    if ((hero.kind === "look" || hero.kind === "image") && !hero.cut && !hero.crop) {
      const crop = { x: .26, y: .36, w: .48, h: .26 }, base = ratioOf(hero);
      const [d] = put({ ...hero, id: uid(), crop, ratio: base * crop.h / crop.w, cut: undefined, w: lead.w * .44, rot: 5, edge: "paper",
        x: lead.x + lead.w * .62, y: lead.y + leadH * .74, enter: true });
      cropId = d.id;
      await step(d.id, "Cropping a detail");
    }
    // the colours pulled out as chips
    const chips = kids().filter((k) => k.kind === "colour");
    const fresh = palette.filter((h) => !chips.some((c) => c.hex === h)).slice(0, Math.max(0, 5 - chips.length));
    const added = fresh.length ? put(...fresh.map((hex) => ({ id: uid(), kind: "colour", hex, w: 72, parent: fid, x: f.x, y: f.y, enter: true }))) : [];
    [...chips, ...added].forEach((c, i) => patch(c.id, { x: f.x + 30 + i * 64, y: f.y + f.h - 120 + (i % 2) * 6, rot: i % 2 ? 2 : -2, w: 72 }));
    if (chips.length || added.length) await step((chips[0] || added[0]).id, "Pulling out the colours");
    // the words: a headline, and notes as clippings
    const texts = kids().filter((k) => k.kind === "text");
    let head = texts.find((t) => (t.style || "headline") === "headline");
    if (head) patch(head.id, { x: f.x + 30, y: f.y + 34, rot: 0 });
    else if (title) [head] = put({ id: uid(), kind: "text", text: title, style: "headline", size: title.length > 16 ? 40 : 56, w: 400, parent: fid, x: f.x + 30, y: f.y + 34, enter: true });
    texts.filter((t) => t !== head).forEach((t, i) => patch(t.id, { style: t.style === "plain" ? "plain" : "clipping", x: f.x + f.w - 290, y: f.y + f.h - 150 - i * 70, rot: 2 - i * 3 }));
    if (head) await step(head.id, "Setting the title");
    // the order of the layers: the lead below, the cut-out and the words on top
    const rank = new Map([[hero.id, 1], ...order.slice(1).map((k, i) => [k.id, 2 + i / 100]), [cropId, 3], [cutId, 4]]);
    setNodes((ns) => [...ns].sort((a, b) => {
      const r = (n) => (n.parent !== fid ? 0 : n.kind === "colour" ? 5 : n.kind === "text" ? 6 : rank.get(n.id) ?? 2.5);
      return r(a) - r(b);
    }));
    reveal([fid]);
  };

  /** Carries out one of the stylist's canvas actions. ``idOf`` turns its #numbers into things on the wall. */
  const perform = async (a, idOf, did = []) => {
    const id = (r) => { const x = idOf(r); return x && get(x) ? x : null; };
    const name = (r) => `#${r}`;
    if (a.do === "link" && id(a.a) && id(a.b)) { link(id(a.a), id(a.b)); visit(id(a.b), "Threaded"); did.push(`threaded ${name(a.a)} into ${name(a.b)}`); return id(a.b); }
    if (a.do === "note" && id(a.on)) { noteOn(id(a.on), a.text); visit(id(a.on), "Noted"); did.push(`noted “${a.text}” on ${name(a.on)}`); return id(a.on); }
    if (a.do === "pin" && id(a.on)) {
      const at = id(a.on);
      if (Array.isArray(a.pictures) && !a.pictures.length) return null;
      await pinOn(at, a.q, a.n || 2, a.pictures); did.push(`pinned pictures of ${a.q} on ${name(a.on)}`); return at;
    }
    if (a.do === "board") { const fid = await buildBoard(a); if (fid) did.push(`made a board, “${a.title}”`); return fid; }
    if (a.do === "compose" && id(a.on)) {
      const at = id(a.on), f = get(at)?.kind === "frame" ? at : get(at)?.parent;
      if (f) { await artDirect(f, a); did.push(`laid ${name(a.on)} out as a collage`); return f; }
    }
    if (a.do === "dress") {
      const from = (a.from || []).map(id).filter(Boolean);
      if (from.length) { dressFrom(from, null, a.mood ? { mood: a.mood } : {}); did.push(`dressed a new outfit from ${(a.from || []).map(name).join(", ")}${a.mood ? `, leaning ${a.mood}` : ""}`); return from[0]; }
    }
    if (a.do === "refine" && get(id(a.on))?.kind === "outfit") {
      now.current.target = id(a.on); setTarget(id(a.on)); visit(id(a.on), "Changing it"); change(a.change || { mood: a.text });
      did.push(`changed ${name(a.on)}: ${a.text}`); return id(a.on);
    }
    if (a.do === "swap" && get(id(a.on))?.kind === "outfit") { const at = id(a.on); if (await swapSlot(at, a.slot, a.query)) did.push(`swapped the ${a.slot} of ${name(a.on)} for ${a.query}`); return at; }
    return null;
  };

  /** The stylist: a local language model, so this takes a while and can be stopped. It reads the whole wall (and
   *  looks at its pictures), puts its cards in one tidy column next to what they are about, and works on the wall
   *  itself while its cursor goes from thing to thing. ``skill`` is what the router already recognised. */
  const ask = async (text, anchor, about = [], skill = "") => {
    const list = about.length ? about : anchor && get(anchor) ? [get(anchor)] : [];
    const { items, ids } = boardList(), refOf = Object.fromEntries(Object.entries(ids).map(([r, id]) => [id, r]));
    const selection = list.map((n) => ({ type: n.kind, text: `${refOf[n.id] ? `#${refOf[n.id]} ` : ""}${inWords(n, now.current.nodes.filter((k) => k.parent === n.id))}` }));
    abort.current = new AbortController();
    run.current = `run-${Date.now().toString(36)}`;
    const doing_ = { t: "The stylist is thinking" };      // what it is doing; the model's progress is added to it
    setBusy(doing_.t); setNotice(null);
    cursorAt(anchor || selected[0], "Reading the board");
    const history = messages.slice(-6).map((m) => ({ role: m.role, text: m.text }));   // the turns before this one
    const did = [];                                       // what it did on the wall, remembered with its answer
    const start = anchor && get(anchor) ? anchor : null, placed = {};
    let started = false, focus = start, col = null, last = null;
    const begin = () => { if (!started) { commit(); started = true; } };
    const spot = (w) => {
      if (!col) { col = beside(focus, w, 340); return col; }
      const l = get(last);
      return freeSpot(now.current.nodes, col.x, l ? l.y + heightOf(l) + 24 : col.y, w, 200, 24);
    };
    const drop = (card) => {
      begin();
      const had = card.id && placed[card.id] && get(placed[card.id]);
      if (had) { patch(had.id, { card }); return visit(had.id, "Updated it"); }       // the same card, made again: replaced
      if (card.type === "outfit") return placeOutfit(card, focus);
      const about = card.target && ids[card.target] && get(ids[card.target]) ? ids[card.target] : null;
      if (about && !col) focus = about;                   // a critique or a direction goes next to what it is about
      if (about) card = { ...card, targetId: about };
      const kind = card.type === "shop" ? "rack" : "card", w = kind === "rack" ? WIDTH.rack : CARD_WIDTH[card.type] || 400;
      const [n] = put({ id: uid(), kind, type: card.type, card, w, ...spot(w), enter: true });
      if (card.id) placed[card.id] = n.id;
      if (about) link(about, n.id); else if (!last && start) link(start, n.id);
      last = n.id; reveal([n.id]);
      setTimeout(() => cursorAt(n.id, "Put it here"), 80);
    };
    let queue = Promise.resolve();                        // actions run one after another, each with its own steps on the wall
    const doing = (a) => { begin(); queue = queue.then(async () => { const at = await perform(a, (r) => ids[r], did); if (at) focus = focus || at; }).catch(() => {}); };
    const says = { search: "Searching the web", kg: "Reading the knowledge graph", style: "Putting looks together", brand: "Writing the brand DNA",
      trend: "Weighing the trend", goes_with: "Checking what goes together", forecast: "Forecasting sales", shop: "Looking through the shops",
      link: "Threading things together", note: "Writing on the board", pin: "Finding pictures for the board", dress: "Dressing from the board", refit: "Changing the outfit",
      look: "Looking closer", review: "Reviewing it" };
    try {
      let answer = "", sources = [], failed = false, why = "";
      const seen = [...new Set(now.current.nodes.flatMap((k) => [k.src, k.image, k.thumb]).filter((x) => typeof x === "string" && x && !x.startsWith("data:")))].slice(0, 600);
      await api.agentStream({ message: text, selection, board: items, history, max_steps: 6, run_id: run.current, skill, seen }, {
        onStart: (rid) => { run.current = rid; },
        onStep: (s) => { const t = says[(s.match(/(\w+)\s*\[/) || [])[1]] || s.replace(/^·\s*/, ""); setBusy(doing_.t = t); cursorAt(null, t); },
        onProgress: (ev) => setBusy(ev.tokens > 1 ? `${doing_.t} · writing, ${ev.tokens} tokens` : `${doing_.t} · reading`),
        onVisit: (ev) => { setBusy(doing_.t = ev.text); if (ev.target && ids[ev.target]) { visit(ids[ev.target], ev.text); focus = focus || ids[ev.target]; } else cursorAt(null, ev.text); },
        onCard: drop,
        onAction: doing,
        onFinal: (ev) => { answer = ev.answer; sources = ev.sources || []; },
        onError: (m) => { failed = true; why = m || ""; },
      }, abort.current.signal);
      await queue;
      if (failed || !answer) reply(why ? `The stylist stopped: ${why}` : health?.llm?.up === false ? "Ollama is not running. Start it with `ollama serve`."
        : "The stylist came back without an answer. Try again, or a smaller model.",
        skill === "make_board" ? [["Make a quick board without the stylist", () => makeBoard(text.replace(/^\s*(mood\s?board|мудборд)\s*:\s*/i, ""))]] : undefined);
      else {
        if (answer !== "Stopped." && (!started || sources.length || answer.length > 160) && !skill) drop({ type: "answer", text: answer, sources: sources.slice(0, 5) });
        reply(answer + (did.length ? `\n\n_On the board: ${did.join("; ")}._` : ""));
      }
    } catch (e) { reply(e.name === "AbortError" ? "Stopped." : "The stylist cannot be reached. Start Ollama with `ollama serve`."); }
    finally { setBusy(""); abort.current = null; run.current = null; setTimeout(() => setCursor((c) => (c ? { ...c, on: false } : c)), 2500); }
  };

  /** Stop: the page stops listening, and the backend stops thinking after its current step. */
  const halt = () => { if (run.current) api.agentStop(run.current); abort.current?.abort(); };

  // ---- the brand interview -------------------------------------------
  const interview = async (anchor) => {
    const questions = await api.bootstrapQuestions().catch(() => []);
    if (!questions.length) return reply("The backend did not answer, so the interview cannot start.");
    commit();
    const w = 460, [n] = put({ id: uid(), kind: "interview", questions, answers: {}, w, ...beside(anchor, w, 900), enter: true });
    select([n.id]); reveal([n.id]);
    reply("Answer what you know about your house; leave the rest to the stylist. Then press **Create the brand**.");
  };
  const bootstrap = async (id) => {
    const n = get(id); if (!n) return;
    patch(id, { busy: true, error: null });
    setBusy("Designing the brand: a minute or two on a local model");
    try {
      const { cards } = await api.bootstrap(n.answers || {});
      commit();
      let prev = id;
      for (const card of cards) {
        const w = CARD_WIDTH[card.type] || 420, at = prev === id ? beside(id, w, 600) : (() => { const l = get(prev); return freeSpot(now.current.nodes, l.x, l.y + heightOf(l) + 24, w, 400, 24); })();
        const [c] = put({ id: uid(), kind: "card", type: card.type, card, w, ...at, enter: true });
        if (prev === id) link(id, c.id);
        prev = c.id;
      }
      patch(id, { busy: false });
      reply(`**${cards[0]?.name || "Your house"}** is on the board: its DNA and the brand book. Make a moodboard of it, or get dressed in it.`);
      reveal([id, prev]);
    } catch { patch(id, { busy: false, error: "The language model did not answer. Is Ollama running?" }); }
    finally { setBusy(""); }
  };
  /** Buttons on the stylist's cards. */
  const cardAct = (id, what, data) => {
    if (what === "moodboard") return makeBoard(data);
    if (what === "dress") { heard(data); return shop(data, id); }
    if (what === "act") {                                 // an improvement from a critique, or a direction's next step
      const card = get(id)?.card, target = card?.targetId;
      if (!target || !get(target)) return reply("What this card is about is no longer on the board.");
      const did = [];
      perform(data, () => target, did).then(() => { if (did.length) reply(`Done: ${did[0].replace(/#\d+/g, "it")}.`, [["Undo", undo]]); });
    }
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
    if (BRAND_WORDS.test(text)) return interview(selected[0]);
    const current = !fresh && !!get(now.current.target)?.card;
    setBusy("One moment");
    const to = await api.route(text, current).catch((e) => (e.busy ? { to: "busy" } : { to: "ask" }));
    if (to.to === "busy") { setBusy(""); return reply("The server did not answer in 20 s. It is probably out of memory or still loading the model: check `ollama ps` and the terminal with the backend."); }
    if (to.to === "refine") { setBusy(""); return change(to.change); }
    if (to.to === "moodboard") return makeBoard(to.q);
    if (to.to === "pictures") { setBusy(""); setSearch(to.q); setLibrary(true); return reply(`Pictures of **${to.q}** are in the panel on the left.`, [["Make a moodboard of it", () => makeBoard(to.q)]]); }
    if (to.to === "house") return about(to.house, text);
    if (to.to === "shop") return shop(text);
    if (to.to === "brand") { setBusy(""); return interview(selected[0]); }
    // no silent fallback to the quick board: if the stylist cannot be reached, it says so and offers the quick one
    if (["critique", "make_board", "style_board", "compose_board", "board_pictures", "styling", "trend"].includes(to.to)) return ask(text, to.to === "make_board" ? null : selected[0], [], to.to);
    return ask(text, selected[0]);
  };

  // ---- pictures ------------------------------------------------------
  /** The moodboard in use: the selected one (or the one something selected lies on), else the latest, else a new one. */
  const board = () => {
    const all = now.current.nodes, frames = all.filter((n) => n.kind === "frame");
    const near = all.filter((n) => selected.includes(n.id)).map((n) => (n.kind === "frame" ? n.id : n.parent));
    return frames.find((n) => near.includes(n.id)) || frames[frames.length - 1]
      || put({ id: uid(), kind: "frame", name: "", w: WIDTH.frame, h: 640, ...beside(null, WIDTH.frame, 640) })[0];
  };
  /** Pins something where the board has room; whatever lies there already stays where it was put. */
  const pin = (payload) => {
    commit();
    const had = now.current.nodes.length, f = board(), n = { id: uid(), ...payload, parent: f.id, enter: true };
    n.w = payload.w || (payload.w0 && payload.h0 ? Math.max(150, Math.min(300, 210 * Math.sqrt(payload.w0 / payload.h0))) : WIDTH[payload.kind] || 220);
    if (payload.w0 && payload.h0) n.ratio = payload.h0 / payload.w0;
    const h = PICTURE.has(n.kind) ? n.w * ratioOf(n) : 100;
    put({ ...n, ...roomIn(now.current.nodes, f, n.w, h) });
    if (n.kind === "garment") peel(n);
    if (!had) reveal([f.id]);
    return n;
  };
  /** Shop photos lose their studio background, if there is one. */
  const peel = async (n) => {
    const cut = await api.cutOut(readable(n.item.image)).catch(() => null);
    if (cut) patch(n.id, { cut, ratio: undefined });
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
    const w = payload.w || WIDTH[payload.kind] || 220, n = { id: uid(), ...payload, w, enter: true, parent: frameAt(now.current.nodes, at.x, at.y)?.id || null };
    if (payload.w0 && payload.h0) n.ratio = payload.h0 / payload.w0;
    n.x = at.x - w / 2; n.y = at.y - (PICTURE.has(n.kind) ? (w * ratioOf(n)) / 2 : 30);
    put(n); select([n.id]);
    if (n.kind === "garment") peel(n);
  };
  const addPhoto = async (file, at) => {
    try {
      const payload = { kind: "image", src: await shrink(file, 1000), title: file.name?.replace(/\.\w+$/, "") || "Your picture", role: "auto" };
      if (at) drop(payload, at); else pin(payload);
      const n = now.current.nodes[now.current.nodes.length - 1];
      if (n?.src === payload.src) {
        reply("Your picture is on the board. What should happen with it?", [["Review it as a look", () => review(n, n)], ["Dress me like this", () => dressFrom([n.id])], ["Take its colours", () => takeColours(get(n.id) || n)]]);
      }
    } catch { reply("That file is not a picture."); }
  };
  const addUrl = (url, at) => { const p = { kind: "image", src: readable(url), link: url, title: "From the web", role: "auto" }; if (at) drop(p, at); else pin(p); };
  /** Anything dragged in from outside: files, a picture from a web page, or text. */
  const dropIn = (data, at) => {
    const files = [...data.files].filter((f) => f.type.startsWith("image/"));
    if (files.length) return files.forEach((f, i) => addPhoto(f, { x: at.x + i * 40, y: at.y + i * 30 }));
    const src = (data.getData("text/html").match(/<img[^>]+src="(https?:[^"]+)"/) || [])[1]?.replace(/&amp;/g, "&");
    const url = src || data.getData("text/uri-list").split("\n").find((l) => /^https?:/.test(l)), text = data.getData("text/plain").trim();
    if (url) addUrl(url, at); else if (text) drop({ kind: "text", text: text.slice(0, 200), style: "headline" }, at);
  };
  useEffect(() => {
    const paste = (e) => {
      if (e.target.closest?.("input, textarea")) return;
      const files = [...e.clipboardData.files].filter((f) => f.type.startsWith("image/")), text = e.clipboardData.getData("text/plain").trim();
      if (files.length) files.forEach((f) => addPhoto(f));
      else if (/^https?:\/\/\S+$/.test(text)) addUrl(text);
      else if (text) pin({ kind: "text", text: text.slice(0, 200), style: "headline" });
    };
    window.addEventListener("paste", paste);
    return () => window.removeEventListener("paste", paste);
  });
  /** Colours are read once per picture; they tint the room, and those of mood pictures lead the outfit. */
  const seen = async (id) => {
    const n = get(id); if (!n || n.colours) return;
    const colours = await coloursOf(n.kind === "garment" ? n.cut || readable(n.item.image) : srcOf(n)).catch(() => null);
    if (colours) patch(id, { colours });
  };
  const takeColours = async (n) => {
    const hexes = (n.colours || await coloursOf(n.kind === "garment" ? readable(n.item.image) : srcOf(n)).catch(() => [])).slice(0, 5);
    if (!hexes.length) return reply("The colours of this picture could not be read.");
    commit();
    const y = n.y + heightOf(n) + 18;
    select(put(...hexes.map((hex, i) => ({ id: uid(), kind: "colour", hex, w: 72, x: n.x + i * 60, y, rot: i % 2 ? 2 : -2, parent: n.parent, enter: true }))).map((c) => c.id));
  };
  const cutAuto = async (n, what) => {
    setBusy("Cutting it out");
    try {
      const cut = await api.cutOut(n.kind === "garment" ? readable(n.item.image) : n.src || api.assetUrl(n.image), what);
      if (cut) { commit(); patch(n.id, { cut, whole: n.whole || { crop: n.crop, clip: n.clip, ratio: n.ratio }, crop: undefined, clip: undefined, ratio: undefined, edge: n.edge === "torn" || n.edge === "tape" ? "none" : n.edge }); }
      else reply(what === "clothes" ? "No clothes found in this picture." : "There is no clear subject here. Take the scissors and cut it by hand.", [["Scissors", () => setCutting({ id: n.id, mode: "free" })]]);
    } catch { reply("The picture could not be cut: the backend did not answer."); }
    finally { setBusy(""); }
  };
  const copy = (ids) => {
    commit();
    const add = now.current.nodes.filter((n) => ids.includes(n.id) && FREE.has(n.kind)).map((n) => ({ ...n, id: uid(), x: n.x + 22, y: n.y + 22 }));
    put(...add); select(add.map((n) => n.id));
    return add.map((n) => n.id);
  };
  const layer = (ids, up) => { commit(); setNodes((ns) => { const a = ns.filter((n) => ids.includes(n.id)), b = ns.filter((n) => !ids.includes(n.id)); return up ? [...b, ...a] : [...a, ...b]; }); };

  // ---- whole moodboards ------------------------------------------------
  /** "moodboard: rainy Berlin": pictures from everywhere, their colours and the words, already laid out. */
  const makeBoard = async (q) => {
    if (!q) { place("frame"); return reply("An empty moodboard. Drop, paste or search for anything."); }
    setBusy("Collecting pictures");
    try {
      const { pictures, missing } = await api.inspire(q);
      const take = (test, n) => pictures.filter(test).slice(0, n);
      const chosen = [...take((p) => p.kind === "image" && p.street === undefined, 5), ...take((p) => p.kind === "look", 2), ...take((p) => p.street !== undefined, 1)];
      if (!chosen.length) return reply(`Nothing found for “${q}”. Try other words.`);
      commit();
      const f = { id: uid(), kind: "frame", name: "", w: 960, h: 680, paper: "white", ...beside(null, 960, 680) };
      const edges = ["none", "paper", "torn", "none", "tape"];
      put(f, ...chosen.map((p, i) => ({ id: uid(), ...p, w: 240, ratio: p.w0 && p.h0 ? p.h0 / p.w0 : p.kind === "look" ? 1.5 : 1.25, edge: edges[i % 5], parent: f.id, x: f.x, y: f.y, enter: true })),
        { id: uid(), kind: "text", text: q, style: "headline", size: q.length > 18 ? 38 : 54, w: 460, parent: f.id, x: f.x, y: f.y });
      setNodes((ns) => collage(ns, f.id)); select([f.id]); reveal([f.id]); setTarget(null);
      setSearch(q); setLibrary(WIDE());
      reply(`A board for **${q}**. Swap pictures, cut them, or deal the layout again.${missing.includes("web") ? " The web did not answer, so it is made from runway and street photos." : ""}`, [["Dress me from this", () => dressFrom([f.id])], ["Undo", undo]]);
      palette(f, chosen.slice(0, 4).map((p) => api.assetUrl(p.thumb || p.src || p.image)));      // follows once the pictures are there
    } catch { reply("The picture search did not answer."); }
    finally { setBusy(""); }
  };
  const palette = async (f, srcs) => {
    const found = (await Promise.all(srcs.map((s) => coloursOf(s, 2).catch(() => [])))).flat();
    if (!get(f.id)) return;
    put(...[...new Set(found)].slice(0, 5).map((hex, i) => ({ id: uid(), kind: "colour", hex, w: 84, parent: f.id, rot: i % 2 ? 2 : -2, x: f.x + 26 + i * 72, y: f.y + f.h - 132, enter: true })));
  };
  /** The outfit as a collage of cut-out clothes, laid out the way they are worn. */
  const layOut = async (id) => {
    const o = get(id), slots = o?.card?.slots || []; if (!slots.length) return;
    setBusy("Cutting out the clothes");
    const cuts = await Promise.all(slots.map((s) => api.cutOut(readable(s.options[0].image)).catch(() => null)));
    commit(); setBusy("");
    const W = 760, H = 860, spot = beside(id, W, H);
    const f = { id: uid(), kind: "frame", name: o.card.title, w: W, h: H, paper: "bone", ...spot };
    const at = { outer: [.30, .32, .42, -3], top: [.62, .30, .34, 2], dress: [.45, .42, .46, 0], bottom: [.57, .63, .34, 1], shoes: [.27, .84, .27, -4], bag: [.83, .74, .24, 5], hat: [.84, .16, .22, 6] };
    put(f, ...["dress", "bottom", "top", "outer", "shoes", "bag", "hat"].flatMap((slot) => slots.map((s, i) => [s, cuts[i]]).filter(([s]) => s.slot === slot)).map(([s, cut]) => {
      const [cx, cy, w, rot] = at[s.slot] || [.5, .5, .3, 0];
      return { id: uid(), kind: "garment", item: s.options[0], cut, w: w * W, rot, parent: f.id, x: f.x + (cx - w / 2) * W, y: f.y + cy * H - w * W * .62, enter: true };
    }));
    select([f.id]); reveal([f.id]);
  };
  const savePicture = async (f) => {
    setBusy("Painting the picture");
    try {
      const url = await picture(f, now.current.nodes.filter((n) => n.parent === f.id)), a = document.createElement("a");
      a.href = url; a.download = `${(f.name || "moodboard").replace(/[\\/:]+/g, " ")}.png`; a.click();
      reply("The board is in your downloads as a PNG.");
    } catch { reply("The picture could not be saved."); }
    finally { setBusy(""); }
  };
  const review = async (n, src, occasion) => {
    setBusy("Looking at the picture");
    try {
      const res = await api.analyzeAny(typeof src === "string" ? src : srcOf(src), occasion);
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
  const place = (kind, value) => {
    if (kind === "interview") return interview();
    commit();
    const more = { frame: { name: "", h: 640 }, text: { text: "", style: "headline", editing: true }, colour: { hex: value }, sketch: { strokes: [] } }[kind], w = WIDTH[kind];
    if (kind === "frame") { const [n] = put({ id: uid(), kind, w, ...beside(null, w, 640), ...more, enter: true }); select([n.id]); return reveal([n.id]); }
    const f = now.current.nodes.some((n) => n.kind === "frame") ? board() : null;
    const spot = f ? roomIn(now.current.nodes, f, w, 120) : beside(null, w, 120);
    const [n] = put({ id: uid(), kind, w, ...spot, parent: f?.id || null, ...more, enter: true });
    select([n.id]);
  };
  const save = async () => {
    const title = name.trim() || `Board ${new Date().toLocaleDateString("en-GB")}`;
    setName(title);
    try { await api.saveBoard(title, { ...snapshot(), name: title }, boardId); setSaved(`Saved ${new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}`); reply(`Saved as “${title}”.`); if (boards) openBoards(); }
    catch { reply("The board could not be saved: the backend did not answer."); }
  };
  const openBoards = () => api.listBoards().then(setBoards).catch(() => setBoards([]));
  const openBoard = async (id) => {
    try {
      const d = await api.getBoard(id), s = migrate(d.state);
      commit(); setNodes(s.nodes); setEdges(s.edges); setName(s.name || d.name || ""); setBoardId(d.id || id); setTarget(null); select([]); setDetail(null); setBoards(null);
      setTimeout(() => canvas.current.fit(inset()), 120);
    } catch { reply("That board could not be opened."); }
  };
  const fresh = () => { commit(); setNodes([]); setEdges([]); setName(""); setBoardId(boardKey()); setSaved(""); setTarget(null); setDetail(null); setBoards(null); setNotice({ text: "A clean board.", links: [["Undo", undo]] }); };

  useEffect(() => {
    const key = (e) => {
      const typing = e.target.closest?.("input, textarea");
      if (e.key === "Escape") { setCutting(null); setDetail(null); select([]); setBoards(null); }
      if (typing) return;
      if ((e.metaKey || e.ctrlKey) && e.key === "z") { e.preventDefault(); undo(); }
      if ((e.metaKey || e.ctrlKey) && e.key === "d" && selected.length) { e.preventDefault(); copy(selected); }
      if ((e.key === "]" || e.key === "[") && selected.length) layer(selected, e.key === "]");
      const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (step && selected.length) { e.preventDefault(); const k = e.shiftKey ? 20 : 4; setNodes((ns) => ns.map((n) => (selected.includes(n.id) || selected.includes(n.parent) ? { ...n, x: n.x + step[0] * k, y: n.y + step[1] * k } : n))); }
      if ((e.key === "Delete" || e.key === "Backspace") && selected.length) { e.preventDefault(); remove(selected); }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  const actions = (sel) => {
    const ids = sel.map((n) => n.id), n = sel[0], kids = nodes.filter((k) => k.parent === n.id);
    const del = ["Delete", () => remove(ids), "danger"];
    if (sel.length > 1) {
      const f = sel.every((x) => x.parent && x.parent === n.parent);
      return [["Dress me from these", () => dressFrom(ids), "primary"], ...(f ? [] : [["Make a moodboard", () => group(ids)]]), ["Copy", () => copy(ids)], ["To front", () => layer(ids, true)], ["To back", () => layer(ids, false)],
        ["Ask the stylist", () => { heard("How do these work together?"); ask("How do these work together as one direction? Be specific.", n.id, sel); }], del];
    }
    const talk = (label, text) => [label, () => { heard(text); ask(text, n.id); }];
    const skill = (label, text, name, style) => [label, () => { heard(text); ask(text, n.id, [], name); }, style];
    const change = (fields) => { commit(); patch(n.id, fields); };
    const relay = (how) => { commit(); setNodes((ns) => how(ns, n.id)); };
    const house = n.kind === "look" && n.title.split(" — ")[0];
    const layers = [["Bring to front", () => layer(ids, true)], ["Send to back", () => layer(ids, false)], ["Copy", () => copy(ids)]];
    const edgesOf = [["none", "Plain"], ["paper", "White border"], ["torn", "Torn"], ["tape", "Taped"]].filter(([e]) => !(n.cut && e === "torn")).map(([edge, name]) => [name, () => change({ edge }), (n.edge || "none") === edge]);
    const cuts = [["Scissors: cut around it", () => setCutting({ id: n.id, mode: "free" })], ["Scissors: straight cut", () => setCutting({ id: n.id, mode: "box" })], ["Only the subject", () => cutAuto(n)],
      ...(n.kind === "garment" ? [] : [["Only the clothes", () => cutAuto(n, "clothes")]]),
      ...(n.cut || n.crop ? [["Back to the whole picture", () => change({ cut: undefined, crop: undefined, clip: undefined, ratio: undefined, whole: undefined })]] : [])].filter(([label]) => !(n.cut && label.startsWith("Scissors")));
    const refitAll = () => setNodes((ns) => ns.map((x) => (x.kind === "outfit" ? { ...x, key: null } : x)));
    const roles = n.role !== undefined || n.kind === "look" ? [["Read it as an outfit", () => { change({ role: "wear" }); refitAll(); }, n.role === "wear" || (n.kind === "look" && n.role !== "mood")],
      ["Only its mood and colours", () => { change({ role: "mood" }); refitAll(); }, n.role === "mood"]] : [];
    const by = {
      frame: () => [...(kids.length ? [["Dress me from this", () => dressFrom(ids), "primary"], ["Arrange", [["Art-directed collage", () => artDirect(n.id, { title: n.name || "" })], ["Collage, dealt anew", () => relay(collage)], ["Even columns", () => relay(grid)]]]] : []),
        ["Paper", Object.entries(PAPERS).map(([id, hex]) => [id[0].toUpperCase() + id.slice(1), () => change({ paper: id }), (n.paper || "white") === id]).concat(kids.filter((k) => k.kind === "colour").slice(0, 4).map((k) => [k.hex.toUpperCase(), () => change({ paper: k.hex }), n.paper === k.hex]))],
        ...(kids.length ? [skill("Give it a direction", "Style this moodboard: give it a direction.", "style_board"),
          ["More", [skill("Add pictures that fit", "Add pictures that fit my moodboard.", "board_pictures"),
            skill("Rate the board", "Rate this moodboard and say what to add or remove.", "critique"),
            ["Save as picture", () => savePicture(n)], talk("Ask the stylist", "Describe the mood of this board and what would complete it.")]]] : [])],
      look: () => [["Dress me like this", () => dressFrom(ids), "primary"], ["Cut", cuts], ["Edge", edgesOf], ["Take its colours", () => takeColours(n)],
        ["More", [...(n.parent ? [] : [skill("Rate it", "Rate this look and say what to improve.", "critique")]), ...layers, ["Mirror", () => change({ flip: !n.flip })], ...roles, ["More looks like it", () => { setSearch(`${house} ${(n.title.match(/\d{4}/) || [""])[0]}`); setLibrary(true); }], [`About ${house}`, () => about(house, `Tell me about ${house}`)]]]],
      image: () => [["Dress me from this", () => dressFrom(ids), "primary"], ["Cut", cuts], ["Edge", edgesOf], ["Take its colours", () => takeColours(n)],
        ["More", [...layers, ["Mirror", () => change({ flip: !n.flip })], ...roles, n.parent ? ["Review it as a look", () => review(n, n)] : skill("Rate it", "Rate this look and say what to improve.", "critique"), ...(n.link ? [["Where it is from", () => window.open(n.link, "_blank", "noreferrer")]] : [])]]],
      garment: () => [["Build an outfit", () => dressFrom(ids), "primary"], ["Details", () => setDetail({ node: n.id })], ["Cut", cuts], ["Edge", edgesOf],
        ["More", [...layers, ["Mirror", () => change({ flip: !n.flip })], ["Take its colours", () => takeColours(n)], ["More like it", () => act("similar", n.item, n.id)], ["For less", () => act("cheaper", n.item, n.id)]]]],
      text: () => [["Write", () => patch(n.id, { editing: true })], ["Style", [["headline", "Headline"], ["plain", "Plain"], ["clipping", "Newspaper clipping"]].map(([style, name]) => [name, () => change({ style }), (n.style || "headline") === style])], ["Dress me from this", () => dressFrom(ids)], ["Find pictures", () => { setSearch(n.text.trim()); setLibrary(true); }], ["More", [...layers, ["Ask the stylist", () => { heard(n.text); ask(n.text.trim(), n.id); }]]]],
      colour: () => [["Dress me in this", () => dressFrom(ids), "primary"], ...(n.parent ? [["Paper in this colour", () => { commit(); patch(n.parent, { paper: n.hex }); }]] : []), ["More", layers]],
      sketch: () => [["Read the silhouette", () => review(n, sketchImage(n), "hand-drawn silhouette sketch"), "primary"], ["Clear", () => { commit(); patch(n.id, { strokes: [] }); }]],
      outfit: () => [skill("Rate it", "Rate this outfit and tell me what to improve.", "critique", "primary"),
        ["Change it in words", () => { setTarget(n.id); document.querySelector(".ask .field input")?.focus(); }], talk("Ask the stylist", "Why does this outfit work?")],
    }[n.kind];
    return [...(by ? by() : [talk("Ask further", "Expand on this and suggest a next step.")]), del];
  };

  const on = { patch, refit, another, copy, seen, layOut, bootstrap, cardAct,
    write: (at) => { commit(); const [n] = put({ id: uid(), kind: "text", text: "", style: "headline", editing: true, w: WIDTH.text, x: at.x, y: at.y - 26, parent: frameAt(now.current.nodes, at.x, at.y)?.id || null }); select([n.id]); },
    open: (n, e) => { if (n.kind === "text") patch(n.id, { editing: true }); else if (n.kind === "colour") e.currentTarget.querySelector("input")?.click(); else if (n.kind === "garment") setDetail({ node: n.id }); else if (PICTURE.has(n.kind) && !n.cut) setCutting({ id: n.id, mode: "free" }); else if (n.kind === "frame" && !e.target.closest("input")) on.write(canvas.current.world(e.clientX, e.clientY)); },
    snip: (n, pts, h) => { const p = snip(n, pts, h); if (p) { commit(); put({ ...p, edge: n.edge === "none" || !n.edge ? "paper" : n.edge, colours: undefined }); } },
    pull, pin, say, ask, shop: (t) => { heard(t); shop(t); }, pulled: () => dragged.current,
    detail: (d) => { setDetail(d); const n = get(d.node); if (n && WIDE()) canvas.current.peek(bounds([n]), inset(true)); },
    pieces: async (id, { pieces, title }) => { setBusy("Looking through the shops"); try { const card = await api.shopOutfit({ pieces, title }); if (card.slots?.length) placeOutfit(card, id); else reply(card.note || "None of these are in stock."); } catch { reply("The shop did not answer."); } finally { setBusy(""); } } };
  const aim = nodes.find((n) => n.id === target);
  /** Suggestions under the input, from what is on the wall: they show what the stylist can do with it. */
  const hints = useMemo(() => {
    const has = (kind, type) => nodes.some((n) => !n.parent && n.kind === kind && (!type || n.card?.type === type));
    const out = [];
    if (selected.length > 1) out.push("How do these work together?");
    if (has("outfit")) out.push("Rate my outfit");
    if (has("frame")) out.push(nodes.filter((k) => k.parent && PICTURE.has(k.kind)).length >= 3 ? "Style my moodboard" : "Give my moodboard a direction");
    if (has("card", "trend") && (has("outfit") || has("frame"))) out.push(has("outfit") ? "Link the trend to my outfit" : "Link the trend to my moodboard");
    else if (has("frame")) out.push("What's trending that fits my moodboard?");
    if (has("frame")) out.push("Add pictures that fit my moodboard");
    else out.push("moodboard: rainy Berlin");
    if (!has("interview")) out.push("Build my brand");
    return out.slice(0, 4);
  }, [nodes, selected]);
  /** One line in the header: what is missing behind the board, else what the shops hold. */
  const status = (() => {
    if (health === null && !stock) return ["Backend offline: start it with ./scripts/run.sh", true];
    const llm = health?.llm;
    if (llm && llm.up === false) return ["Ollama is not running: start it with ollama serve", true];
    if (llm && llm.chat_ready === false) return [`Model missing: ollama pull ${llm.chat_model}`, true];
    if (!stock?.ready) return [stock?.loading ? "Opening the shops…" : "No shop catalogue connected", false];
    const old = Math.floor(AGO(stock.as_of));
    return [`${stock.items.toLocaleString("en")} pieces in ${stock.shops} shops, prices of ${day(stock.as_of)}${old > 7 ? ` (${old} days old: run FashionDealRadar)` : ""}`, old > 7];
  })();
  const air = useMemo(() => tint(nodes), [nodes]);

  return (
    <div className="app" data-library={library} data-detail={!!opened} style={air ? { "--hue": air.hue, "--chroma": air.chroma } : undefined}>
      <Canvas ref={canvas} {...{ nodes, edges, selected, select, setNodes, commit, on, link: (a, b) => { commit(); link(a, b); }, dressFrom, actions, detail, cursor }}
        unlink={(id) => { commit(); setEdges((es) => es.filter((e) => e.id !== id)); }} drop={dropIn} edge={library && WIDE() ? 410 : 90} cutting={cutting}
        cutBar={cutting && (
          <div className="bar cutbar">
            <span>{cutting.mode === "box" ? "Drag a box over what you want" : "Draw around what you want"}. Every piece comes off as its own cut-out.</span>
            <button data-on={cutting.mode === "free"} onClick={() => setCutting({ ...cutting, mode: "free" })}>Freehand</button>
            <button data-on={cutting.mode === "box"} onClick={() => setCutting({ ...cutting, mode: "box" })}>Straight</button>
            <button className="primary" onClick={() => setCutting(null)}>Done</button>
          </div>
        )} />

      <header className="top">
        <h1><a href="/" title="Home">Fashion<em>Graph</em></a></h1>
        <input className="board-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="Untitled board" aria-label="Board name" />
        <nav>
          <button className="btn" aria-expanded={person} onClick={() => setPerson(!person)}>You</button>
          <button className="btn" onClick={save} title={saved || "Save on the server"}>Save</button>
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
        <p className="stock" data-warn={status[1]}>{status[0]}{saved && <span className="saved"> · {saved}</span>}</p>
      </header>

      <Dock open={library} toggle={() => setLibrary(!library)} add={place} />
      {library && <Inspire on={on} search={search} setSearch={setSearch} close={() => setLibrary(false)} addFiles={(fs) => fs.forEach((f) => addPhoto(f))} />}

      {!nodes.length && !library && <p className="blank">Paste a picture, type “moodboard: …”, or double-click to write.</p>}
      <AskBar onSay={say} onPhoto={addPhoto} busy={busy} notice={notice} messages={messages} hints={hints}
        stop={abort.current ? halt : null} target={aim?.card ? aim.card.title : ""} dropTarget={() => setTarget(null)} />
      {person && <Profile profile={profile} setProfile={setProfile} close={() => setPerson(false)} votes={votes}
        openConsult={() => setConsulting(true)} notify={(text) => { setVotes(0); reply(text); }} />}
      {consulting && <Consult close={() => setConsulting(false)} notify={reply}
        done={(n) => { api.tasteStatus().then((t) => setVotes(t.votes || 0)); if (n) reply(`Thanks: ${n} answers. Outfits and searches now lean towards what you liked.`); }} />}
      <div className="zoom">
        <button onClick={() => canvas.current.zoomAt(1 / 1.25)} aria-label="Zoom out">−</button>
        <button onClick={() => canvas.current.fit(inset(!!opened))}>Show all</button>
        <button onClick={() => canvas.current.zoomAt(1.25)} aria-label="Zoom in">+</button>
      </div>

      {opened && <Detail key={detail.node + (detail.slot || detail.item)} item={opened.item} label={opened.slot?.label || ""} options={opened.slot?.options} on={on} close={() => setDetail(null)}
        choose={(o) => { commit(); swapIn(opened.n.id, opened.slot, o); setTarget(opened.n.id); }} vote={vote} act={act} />}
      {ghost && <div className="ghost-drag" style={{ left: ghost.x, top: ghost.y }}>{ghost.payload.kind === "garment" ? <GarmentPhoto item={ghost.payload.item} width={300} /> : <img src={api.assetUrl(ghost.payload.thumb || ghost.payload.src || ghost.payload.image)} alt="" />}</div>}
    </div>
  );
}
