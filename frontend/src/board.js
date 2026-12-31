// The board's data and geometry. Plain functions, no React.
//
// Nodes:  frame (a moodboard) · look (runway) · garment · image (own photo) · text · sketch
//         outfit (fitted from whatever is threaded into it) · rack (search results) · house · card (stylist answers)
// Edges:  {a, b}: "a feeds b". An outfit is dressed from everything that feeds it.

let last = Date.now();
export const uid = () => `n${++last}`;

export const WIDTH = { frame: 900, look: 220, garment: 190, image: 240, text: 320, colour: 92, sketch: 300, outfit: 780, rack: 780, house: 780, card: 420 };
const HEIGHT = { frame: 640, look: 330, garment: 240, image: 300, text: 70, colour: 118, sketch: 430, rack: 720, house: 900, card: 320 };
export const NO_FIT = { budget: 800, gender: null, pins: [], without: [], colours: {}, mood: "", avoid: "" };
/** Things that are placed by hand: they can be turned, resized, layered and pinned to a moodboard. */
export const FREE = new Set(["look", "image", "garment", "text", "colour", "sketch"]);
export const PICTURE = new Set(["look", "image", "garment"]);

export const widthOf = (n) => n.w || WIDTH[n.kind] || 320;
/** What an outfit or a rack will take up, by the number of pieces in it. */
const guess = (n) => (n.kind === "outfit" ? 330 + 335 * Math.max(1, Math.ceil((n.card?.slots?.length || 4) / 3)) : PICTURE.has(n.kind) ? widthOf(n) * (n.ratio || (n.kind === "look" ? 1.5 : 1.25)) : HEIGHT[n.kind] || 200);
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

const PAD = 28, HEAD = 74;
/** Lays the things of a moodboard out in even columns and fits the frame around them. */
export function grid(nodes, frameId) {
  const frame = nodes.find((n) => n.id === frameId), kids = nodes.filter((n) => n.parent === frameId);
  if (!frame || !kids.length) return nodes;
  const cw = 190, gap = 20, cols = Math.max(2, Math.min(kids.length, Math.round((frame.w - 2 * PAD + gap) / (cw + gap))));
  const bottom = Array(cols).fill(frame.y + HEAD), at = {};
  for (const k of kids) {
    const small = k.kind === "colour", w = small ? widthOf(k) : cw, c = bottom.indexOf(Math.min(...bottom));
    at[k.id] = { x: frame.x + PAD + c * (cw + gap), y: bottom[c], w, rot: 0 };
    bottom[c] += (heightOf(k) * w) / widthOf(k) + gap;
  }
  const h = Math.max(...bottom) - frame.y + PAD - gap;
  return nodes.map((n) => (at[n.id] ? { ...n, ...at[n.id] } : n.id === frameId ? { ...n, w: 2 * PAD + cols * (cw + gap) - gap, h: Math.max(320, h) } : n));
}

// Hand-made collage layouts: centre x, centre y, width (shares of the frame) and turn, largest first.
const SCATTER = [
  [[.34, .52, .34, -2], [.66, .40, .27, 3], [.84, .66, .22, -4], [.13, .34, .20, 4], [.56, .80, .20, -3], [.14, .78, .19, -5], [.88, .24, .17, 5], [.44, .22, .16, 2], [.72, .84, .15, 6]],
  [[.68, .50, .36, 2], [.32, .42, .28, -3], [.14, .70, .21, 4], [.45, .78, .22, -2], [.90, .28, .17, 5], [.14, .27, .18, -5], [.88, .78, .18, -4], [.50, .24, .16, 3], [.30, .84, .14, 6]],
  [[.50, .50, .32, 1], [.23, .40, .26, -4], [.78, .42, .26, 4], [.33, .80, .20, 3], [.68, .80, .21, -3], [.10, .76, .16, -6], [.91, .76, .16, 5], [.36, .22, .15, 5], [.64, .20, .14, -5]]];
/** Overlapping, slightly turned, one thing leading. Every call deals the pictures anew. */
export function collage(nodes, frameId, deal = Math.random) {
  const f = nodes.find((n) => n.id === frameId), kids = nodes.filter((n) => n.parent === frameId);
  if (!f || !kids.length) return nodes;
  const shuffle = (a) => a.map((v) => [deal(), v]).sort((p, q) => p[0] - q[0]).map((p) => p[1]);
  const pics = shuffle(kids.filter((k) => PICTURE.has(k.kind) || k.kind === "sketch")), chips = kids.filter((k) => k.kind === "colour"), texts = kids.filter((k) => k.kind === "text");
  const plan = SCATTER[Math.floor(deal() * SCATTER.length)], at = {};
  pics.forEach((k, i) => {
    const [cx, cy, share, rot] = plan[i] || [.12 + .76 * deal(), .25 + .6 * deal(), .13 + .05 * deal(), 14 * deal() - 7];
    const tall = heightOf(k) / widthOf(k);
    const w = Math.min(share * f.w, (0.82 * f.h) / tall);                // long pictures must not leave the board
    at[k.id] = { w, rot, x: f.x + cx * f.w - w / 2, y: clamp(f.y + cy * f.h - (w * tall) / 2, f.y + 16, f.y + f.h - w * tall - 10) };
  });
  chips.forEach((k, i) => { at[k.id] = { rot: (i % 2 ? 1 : -1) * 2, x: f.x + 26 + i * (widthOf(k) - 14), y: f.y + f.h - heightOf(k) - 20 }; });
  texts.forEach((k, i) => { at[k.id] = { x: f.x + 30 + (i % 2) * (f.w * .5), y: f.y + 62 + i * 70, rot: 0 }; });
  const top = (n) => (at[n.id] ? 1 + (n.kind === "colour") + 2 * (n.kind === "text") : 0);
  const order = new Map(pics.map((k, i) => [k.id, -i]));                  // the leading picture lies on top
  return [...nodes].sort((a, b) => top(a) - top(b) || (order.get(a.id) ?? 0) - (order.get(b.id) ?? 0)).map((n) => (at[n.id] ? { ...n, ...at[n.id] } : n));
}
const clamp = (v, lo, hi) => Math.max(lo, Math.min(Math.max(lo, hi), v));

// Art-directed collages: centre x, centre y, width (shares of the frame), turn and edge, the leading picture first.
const EDITORIAL = [
  [[.42, .54, .38, -2, "torn"], [.76, .36, .25, 3, "tape"], [.80, .74, .21, -4, "paper"], [.14, .44, .19, 4, "paper"],
    [.60, .84, .18, -3, "none"], [.16, .78, .17, -5, "tape"], [.90, .14, .15, 5, "paper"], [.54, .18, .15, 2, "none"]],
  [[.58, .52, .38, 2, "none"], [.22, .40, .26, -3, "tape"], [.18, .78, .20, 4, "paper"], [.86, .32, .21, -4, "torn"],
    [.42, .85, .18, 3, "paper"], [.86, .76, .18, -5, "tape"], [.10, .14, .15, 5, "none"], [.66, .15, .15, -2, "paper"]],
  [[.50, .50, .34, 1, "paper"], [.20, .42, .24, -4, "torn"], [.80, .40, .24, 4, "tape"], [.32, .82, .19, 3, "none"],
    [.68, .82, .19, -3, "paper"], [.08, .78, .15, -6, "tape"], [.92, .78, .15, 5, "none"], [.36, .18, .14, 5, "paper"]]];
/** Where each picture of an art-directed collage goes, and with which edge: one leads, the others overlap it
 *  at angles, borders, tape and torn paper alternate. Pictures already cut out keep no edge. */
export function editorial(frame, pics, deal = Math.random) {
  const plan = pics.length > 8 ? dense(pics.length, deal) : EDITORIAL[Math.floor(deal() * EDITORIAL.length)], flip = deal() < .5, at = {};
  pics.forEach((k, i) => {
    let [cx, cy, share, rot, edge] = plan[i] || [.1 + .8 * deal(), .22 + .62 * deal(), .12 + .03 * deal(), 12 * deal() - 6, ["paper", "tape", "none"][i % 3]];
    if (flip) { cx = 1 - cx; rot = -rot; }
    const tall = heightOf(k) / widthOf(k);
    const w = Math.min(share * frame.w, (.7 * frame.h) / tall);
    at[k.id] = { w, rot: rot + (deal() - .5) * 2, edge: k.cut ? "none" : edge,
      x: frame.x + cx * frame.w - w / 2, y: clamp(frame.y + cy * frame.h - (w * tall) / 2, frame.y + 64, frame.y + frame.h - w * tall - 16) };
  });
  return at;
}
/** A plan for a full board (9–18 pictures): the lead larger, the rest on a loose, jittered grid around it, so it
 *  still reads as one collage and not as a contact sheet. */
function dense(n, deal) {
  const edges = ["tape", "paper", "none", "paper", "torn", "tape", "none"];
  const cols = n > 13 ? 6 : 5, rows = n > 13 ? 4 : 3, cells = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const cx = (c + .5) / cols, cy = .2 + (r + .5) * (.72 / rows);
    if (cx > .26 && cx < .56 && cy > .3 && cy < .8) continue;        // the lead lies here
    cells.push([cx + (deal() - .5) * .05, cy + (deal() - .5) * .05]);
  }
  const order = cells.map((p) => [deal(), p]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  const share = n > 13 ? .13 : .15;
  return [[.41, .55, .26, -2, "torn"], ...order.slice(0, n - 1).map(([cx, cy], i) => [cx, cy, share + deal() * .03, (deal() - .5) * 10, edges[i % edges.length]])];
}

/** The paper that lets a palette sing: dark pictures on bone, light ones on slate, the rest on white. */
export function paperFor(palette) {
  if (!palette.length) return "white";
  const dark = palette.filter(isDark).length / palette.length;
  return dark > .6 ? "bone" : dark < .2 ? "slate" : "white";
}

/** Where a w × h thing covers the least of what already lies on the board. */
export function roomIn(nodes, frame, w, h) {
  const kids = nodes.filter((n) => n.parent === frame.id).map(boxOf);
  let best = null;
  for (let y = frame.y + HEAD; y <= Math.max(frame.y + HEAD, frame.y + frame.h - h - 14); y += 26) {
    for (let x = frame.x + PAD; x <= Math.max(frame.x + PAD, frame.x + frame.w - w - PAD); x += 26) {
      const cover = kids.reduce((a, b) => a + Math.max(0, Math.min(x + w, b.x + b.w) - Math.max(x, b.x)) * Math.max(0, Math.min(y + h, b.y + b.h) - Math.max(y, b.y)), 0);
      if (!best || cover < best.cover - 1) best = { x, y, cover };
    }
  }
  return { x: best.x, y: best.y };
}

/** Repeatable noise, so that a torn edge stays the same edge. */
const noise = (seed) => { let s = [...String(seed)].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7); return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) - .5; };
/** The outline of a picture in its own pixels: a rectangle, or what the scissors left. A torn one is ragged, and
 *  the *paper* under the print is torn along a line of its own, so that white fibres show here and there. */
export function outline(n, w, h, paper = false) {
  const base = (n.clip || [[0, 0], [1, 0], [1, 1], [0, 1]]).map(([x, y]) => [x * w, y * h]);
  if (n.edge !== "torn") return base;
  const rnd = noise(n.id + (paper ? "paper" : "print")), out = [], turn = base.reduce((a, [x, y], i) => { const [u, v] = base[(i + 1) % base.length]; return a + x * v - u * y; }, 0) > 0 ? 1 : -1;
  let slow = 0, goal = 0, left = 0;
  base.forEach(([x, y], i) => {
    const [u, v] = base[(i + 1) % base.length], len = Math.hypot(u - x, v - y) || 1, steps = Math.max(1, Math.round(len / 4));
    for (let k = 0; k < steps; k++) {
      if (left-- <= 0) { goal = rnd() * 9; left = 6 + Math.round((rnd() + .5) * 14); }        // long, slow bites...
      slow += (goal - slow) * .22;
      const t = k / steps, off = (slow + rnd() * 2.2 - (paper ? -5 : 3)) * turn;                 // ...with fine fibres on them
      out.push([x + (u - x) * t + ((v - y) / len) * off, y + (v - y) * t - ((u - x) / len) * off]);
    }
  });
  return out;
}
export const pathOf = (pts) => `M${pts.map((p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join("L")}Z`;

/** Cuts *pts* (shares of the visible picture) out of a picture node: a new node, lying where it was cut. */
export function snip(n, pts, h) {
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x = Math.max(0, Math.min(...xs)), y = Math.max(0, Math.min(...ys)), w = Math.min(1, Math.max(...xs)) - x, t = Math.min(1, Math.max(...ys)) - y;
  if (w * t < .003) return null;
  const c = n.crop || { x: 0, y: 0, w: 1, h: 1 }, W = widthOf(n);
  const box = n.flip ? { x: 1 - x - w, w } : { x, w };                  // the photo itself is not mirrored
  const dx = (x + w / 2 - .5) * W, dy = (y + t / 2 - .5) * h, r = ((n.rot || 0) * Math.PI) / 180;
  const cx = n.x + W / 2 + dx * Math.cos(r) - dy * Math.sin(r), cy = n.y + h / 2 + dx * Math.sin(r) + dy * Math.cos(r);
  return { ...n, id: uid(), w: W * w, x: cx - (W * w) / 2 + 16, y: cy - (h * t) / 2 + 12, rot: (n.rot || 0) + 2, ratio: (h * t) / (W * w), enter: true,
    crop: { x: c.x + box.x * c.w, y: c.y + y * c.h, w: c.w * w, h: c.h * t },
    clip: pts.map(([a, b]) => [clamp((a - x) / w, 0, 1), clamp((b - y) / t, 0, 1)]) };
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

/** What a stylist's card threaded into an outfit says to it: a trend's topic, a styling card's title. */
export const cardWords = (c = {}) => ({ trend: c.topic, style: c.title, brand_dna: [c.name, c.aesthetic].filter(Boolean).join(", "), lineage: c.entity }[c.type] || "");

/** The part of a recipe that comes from the board, plus a key that changes with it. ``mood`` pictures (a street, a
 *  painting) give their colours and their feeling; the others are read as outfits. */
export function sourcesOf(list) {
  const looks = list.filter((n) => n.kind === "look" && n.role !== "mood").map((n) => n.look);
  const items = list.filter((n) => n.kind === "garment").map((n) => n.item.id);
  const street = list.filter((n) => n.street !== undefined && n.role !== "mood").map((n) => n.street);
  const photos = list.filter((n) => n.kind === "image" && (n.street === undefined || n.role === "mood"));
  const words = [...list.filter((n) => n.kind === "text").map((n) => n.text.trim()), ...list.filter((n) => n.kind === "card").map((n) => cardWords(n.card))]
    .filter(Boolean).join(" ");
  const palette = list.filter((n) => n.kind === "colour").map((n) => n.hex);
  const tones = [...new Set(list.filter((n) => PICTURE.has(n.kind) && n.role === "mood").flatMap((n) => (n.colours || []).slice(0, 3)))];
  return { recipe: { looks, items, words, street, palette, tones }, photos: photos.map((n) => ({ id: n.id, src: n.cut || n.src, role: n.role || "auto" })),
    count: looks.length + items.length + street.length + photos.length + palette.length + tones.length + (words ? 1 : 0),
    key: JSON.stringify([looks, items, street, words, palette, tones, photos.map((n) => n.id)]) };
}

/** Only what is set, so that recipes stay short. */
export const clean = (o) => Object.fromEntries(Object.entries(o).filter(([, v]) =>
  v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && !v.length) && !(typeof v === "object" && !Array.isArray(v) && !Object.keys(v).length)));

/** Shop photos come from other sites; pixels can only be read through this backend. */
export const readable = (url) => (/^https?:/.test(url || "") ? `/image?url=${encodeURIComponent(url)}` : url);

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

// ---- keeping boards: they hold pictures, which is more than localStorage takes ----
const db = () => new Promise((ok, no) => { const r = indexedDB.open("fashiongraph", 1); r.onupgradeneeded = () => r.result.createObjectStore("kv"); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
export async function keep(key, value) {
  try { const d = await db(); d.transaction("kv", "readwrite").objectStore("kv").put(value, key); }
  catch { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} }
}
export async function recall(key) {
  try { const d = await db(); const v = await new Promise((ok) => { const r = d.transaction("kv").objectStore("kv").get(key); r.onsuccess = () => ok(r.result); r.onerror = () => ok(null); }); if (v) return v; } catch {}
  try { return JSON.parse(localStorage.getItem(key)); } catch { return null; }
}

// ---- colours ----
const lab = ([r, g, b]) => {
  const f = (v) => ((v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4);
  [r, g, b] = [f(r), f(g), f(b)];
  const l = Math.cbrt(.4122 * r + .5363 * g + .0515 * b), m = Math.cbrt(.2119 * r + .6807 * g + .1074 * b), s = Math.cbrt(.0883 * r + .2817 * g + .63 * b);
  return [.2105 * l + .7936 * m - .0041 * s, 1.978 * l - 2.4286 * m + .4506 * s, .0259 * l + .7828 * m - .8087 * s];
};
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
/** The colours a picture lives from: frequent ones first, bright ones counted double, no two alike. */
export function mainColours(pixels, n = 5) {
  const bins = new Map();
  for (let i = 0; i < pixels.length; i += 4) {
    if (pixels[i + 3] < 200) continue;
    const k = ((pixels[i] >> 4) << 8) | ((pixels[i + 1] >> 4) << 4) | (pixels[i + 2] >> 4), b = bins.get(k) || [0, 0, 0, 0];
    b[0]++; b[1] += pixels[i]; b[2] += pixels[i + 1]; b[3] += pixels[i + 2]; bins.set(k, b);
  }
  const all = [...bins.values()].map(([c, r, g, b]) => { const p = [r / c, g / c, b / c], o = lab(p); return { p, o, v: c * (1 + 9 * Math.hypot(o[1], o[2])) }; }).sort((a, b) => b.v - a.v);
  const out = [];
  for (const c of all) { if (out.every((d) => Math.hypot(...d.o.map((v, i) => v - c.o[i])) > .13)) out.push(c); if (out.length === n) break; }
  return out.map(({ p }) => `#${p.map((v) => Math.round(v).toString(16).padStart(2, "0")).join("")}`);
}
export async function coloursOf(src, n) {
  const img = await loadImage(src), c = document.createElement("canvas"), s = 64 / Math.max(img.width, img.height);
  c.width = Math.max(1, img.width * s); c.height = Math.max(1, img.height * s);
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0, c.width, c.height);
  return mainColours(g.getImageData(0, 0, c.width, c.height).data, n);
}
export const loadImage = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error("no picture")); i.src = src; });
/** The room takes on a breath of what hangs in it. */
export function tint(nodes) {
  const hexes = nodes.flatMap((n) => (n.kind === "colour" ? [n.hex, n.hex] : n.colours || []));
  if (!hexes.length) return null;
  const m = hexes.map((h) => lab(rgb(h))).reduce((a, o) => [a[0] + o[1], a[1] + o[2]], [0, 0]).map((v) => v / hexes.length);
  return { hue: ((Math.atan2(m[1], m[0]) * 180) / Math.PI + 360) % 360, chroma: Math.min(.016, Math.hypot(...m) * .3) };
}
export const isDark = (hex) => lab(rgb(hex))[0] < .6;
