// The board's data and geometry. Plain functions, no React.
//
// Nodes:  frame (a moodboard) · look (runway) · garment · image (own photo) · text · sketch
//         outfit (fitted from whatever is threaded into it) · rack (search results) · house · card (stylist answers)
// Edges:  {a, b}: "a feeds b". An outfit is dressed from everything that feeds it.

let last = Date.now();
export const uid = () => `n${++last}`;

export const WIDTH = { frame: 640, look: 180, garment: 180, image: 180, text: 220, sketch: 300, outfit: 780, rack: 780, house: 780, card: 420 };
const HEIGHT = { frame: 480, look: 300, garment: 300, image: 260, text: 90, sketch: 430, rack: 720, house: 900, card: 320 };
export const NO_FIT = { budget: 800, gender: null, pins: [], without: [], colours: {}, mood: "", avoid: "" };

export const widthOf = (n) => n.w || WIDTH[n.kind] || 320;
/** What an outfit or a rack will take up, by the number of pieces in it. */
const guess = (n) => (n.kind === "outfit" ? 330 + 335 * Math.max(1, Math.ceil((n.card?.slots?.length || 4) / 3)) : HEIGHT[n.kind] || 200);
/** Real height once the node is on screen, a guess before that. */
export const heightOf = (n) => (n.kind === "frame" ? n.h : document.getElementById(n.id)?.offsetHeight || guess(n));
export const boxOf = (n) => ({ x: n.x, y: n.y, w: widthOf(n), h: heightOf(n) });

export function bounds(nodes) {
  const b = nodes.map(boxOf);
  const x = Math.min(...b.map((i) => i.x)), y = Math.min(...b.map((i) => i.y));
  return { x, y, w: Math.max(...b.map((i) => i.x + i.w)) - x, h: Math.max(...b.map((i) => i.y + i.h)) - y };
}

/** The first spot at or below (x, y) where a w × h box touches nothing. */
export function freeSpot(nodes, x, y, w, h, gap = 32) {
  const hit = (n) => { const b = boxOf(n); return b.x < x + w + gap && x < b.x + b.w + gap && b.y < y + h + gap && y < b.y + b.h + gap; };
  for (let n, i = 0; i < 200 && (n = nodes.find(hit)); i++) y = n.y + heightOf(n) + gap + 1;
  return { x, y };
}

export const frameAt = (nodes, x, y) =>
  [...nodes].reverse().find((n) => n.kind === "frame" && x > n.x && x < n.x + n.w && y > n.y && y < n.y + n.h);

const PAD = 24, HEAD = 60;
/** Lays the pictures of a moodboard out in columns and fits the frame around them. */
export function tidy(nodes, frameId) {
  const frame = nodes.find((n) => n.id === frameId);
  const kids = nodes.filter((n) => n.parent === frameId);
  if (!frame || !kids.length) return nodes;
  const cw = 180, gap = 18, cols = Math.max(2, Math.min(kids.length, Math.round((frame.w - 2 * PAD + gap) / (cw + gap))));
  const bottom = Array(cols).fill(frame.y + HEAD), at = {};
  for (const k of kids) {
    const span = Math.min(cols, Math.ceil(widthOf(k) / (cw + gap)));
    let c = 0;
    for (let i = 1; i + span <= cols; i++) if (Math.max(...bottom.slice(i, i + span)) < Math.max(...bottom.slice(c, c + span)) - 8) c = i;
    const y = Math.max(...bottom.slice(c, c + span));
    at[k.id] = { x: frame.x + PAD + c * (cw + gap), y };
    for (let i = c; i < c + span; i++) bottom[i] = y + heightOf(k) + gap;
  }
  const h = Math.max(...bottom) - frame.y + PAD - gap;
  return nodes.map((n) => (at[n.id] ? { ...n, ...at[n.id] } : n.id === frameId ? { ...n, w: 2 * PAD + cols * (cw + gap) - gap, h } : n));
}

/** Grows a frame so that everything in it stays inside. */
export function hug(nodes, frameId) {
  const f = nodes.find((n) => n.id === frameId), kids = nodes.filter((n) => n.parent === frameId);
  if (!f || !kids.length) return nodes;
  const b = bounds(kids);
  const x = Math.min(f.x, b.x - PAD), y = Math.min(f.y, b.y - HEAD);
  const w = Math.max(f.x + f.w, b.x + b.w + PAD) - x, h = Math.max(f.y + f.h, b.y + b.h + PAD) - y;
  return nodes.map((n) => (n.id === frameId ? { ...n, x, y, w, h } : n));
}

/** Everything that feeds *id*: threads are followed backwards, and a moodboard stands for what is on it. */
export function feeding(nodes, edges, id) {
  const seen = new Set([id]), out = [];
  const visit = (at) => {
    for (const from of [...edges.filter((e) => e.b === at).map((e) => e.a), ...nodes.filter((n) => n.parent === at).map((n) => n.id)]) {
      const n = nodes.find((m) => m.id === from);
      if (!n || seen.has(from)) continue;
      seen.add(from);
      if (n.kind !== "outfit") { out.push(n); visit(from); }
    }
  };
  visit(id);
  return out;
}

/** The part of a recipe that comes from pictures, garments and notes, plus a key that changes with them. */
export function sourcesOf(list) {
  const looks = list.filter((n) => n.kind === "look").map((n) => n.look);
  const items = list.filter((n) => n.kind === "garment").map((n) => n.item.id);
  const photos = list.filter((n) => n.kind === "image");
  const words = list.filter((n) => n.kind === "text").map((n) => n.text.trim()).filter(Boolean).join(" ");
  return { looks, items, words, photos: photos.map((n) => n.src), count: looks.length + items.length + photos.length + (words ? 1 : 0),
    key: JSON.stringify([looks, items, words, photos.map((n) => n.id)]) };
}

/** Only what is set, so that recipes stay short. */
export const clean = (o) => Object.fromEntries(Object.entries(o).filter(([, v]) =>
  v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && !v.length) && !(typeof v === "object" && !Array.isArray(v) && !Object.keys(v).length)));

/** Boards saved by the earlier version. */
export function migrate(state) {
  const nodes = (state?.nodes || []).filter((n) => n.kind !== "starter").map((n) => {
    if (n.kind !== "card") return { ...n, enter: false };
    if (n.card?.type === "shop") return { ...n, kind: "rack", w: WIDTH.rack };
    if (n.card?.type === "outfit") return { ...n, kind: "outfit", w: WIDTH.outfit, fit: { ...NO_FIT, budget: n.card.budget || null }, recipe: null };
    return { ...n, enter: false };
  });
  return { nodes, edges: state?.edges || [], name: state?.name || "" };
}

/** "Prada — Fall 2020 Ready-to-Wear" → "Prada, Fall 2020" */
export const brief = (title) => title.replace(" Ready-to-Wear", "").replace(" — ", ", ");
export const eur = (n) => `${Math.round(n).toLocaleString("en")} €`;
export const day = (iso) => (iso ? new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short" }) : "");
/** Shopify keeps originals of several megabytes; ask it for what is shown. */
export const photo = (url, width = 600) =>
  (/cdn\.shopify\.com/.test(url || "") && !/[?&]width=/.test(url) ? `${url}${url.includes("?") ? "&" : "?"}width=${width}` : url);
