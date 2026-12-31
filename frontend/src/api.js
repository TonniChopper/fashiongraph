// Thin client for the FashionGraph backend. Same-origin by default (the backend
// serves this app in production); in dev, Vite proxies the API paths → :8000.
const BASE = import.meta.env.VITE_API_BASE ?? "";

async function post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} → ${res.status}`);
  return res.json();
}

// The one router. `selection` are the canvas cards the user is acting on (the
// referent for "this" / refine).
export function agent({ message, selection = [], learn = true, maxSteps = 4 }) {
  return post("/agent", { message, selection, learn, max_steps: maxSteps });
}

export async function analyze(file, occasion = "") {
  const form = new FormData();
  form.append("file", file, file.name || "upload.png");
  form.append("occasion", occasion);
  const res = await fetch(`${BASE}/analyze`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`/analyze → ${res.status}`);
  return res.json();
}

// Analyze a data-URL (used for canvas sketches / pasted images).
export function dataUrlToBlob(dataUrl) {
  const [meta, b64] = dataUrl.split(",");
  const mime = (meta.match(/:(.*?);/) || [])[1] || "image/png";
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return new Blob([arr], { type: mime });
}

export function analyzeDataUrl(dataUrl, occasion = "") {
  const blob = dataUrlToBlob(dataUrl);
  blob.name = "sketch.png";
  return analyze(blob, occasion);
}

/** Reviews any picture on the board: data URL, or one served by the backend. */
export const analyzeAny = async (src, occasion = "") => analyze(new File([await bytes(src)], "picture.jpg"), occasion);

// Compose/review several images (+ optional note) together in one vision call.
export async function compose(dataUrls = [], note = "") {
  const form = new FormData();
  dataUrls.forEach((u, i) => form.append("files", dataUrlToBlob(u), `piece${i}.jpg`));
  form.append("note", note);
  const res = await fetch(`${BASE}/compose`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`/compose → ${res.status}`);
  return res.json();
}

// Streamed agent run (SSE over POST): live step/card events, then final.
export async function agentStream(body, h, signal) {
  const res = await fetch(`${BASE}/agent/stream`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
  });
  if (!res.ok || !res.body) throw new Error(`/agent/stream → ${res.status}`);
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const line = buf.slice(0, i); buf = buf.slice(i + 2);
      const data = line.split("\n").find((l) => l.startsWith("data:"));
      if (!data) continue;
      let ev; try { ev = JSON.parse(data.slice(5).trim()); } catch { continue; }
      if (ev.type === "start") h.onStart?.(ev.run_id);
      else if (ev.type === "step") h.onStep?.(ev.text);
      else if (ev.type === "visit") h.onVisit?.(ev);
      else if (ev.type === "progress") h.onProgress?.(ev);
      else if (ev.type === "card") h.onCard?.(ev.card);
      else if (ev.type === "action") h.onAction?.(ev.action);
      else if (ev.type === "final") h.onFinal?.(ev);
      else if (ev.type === "error") h.onError?.(ev.message);
    }
  }
}

// Shop — real garments from FashionDealRadar's live database. Every call returns a card.
export const shopStatus = () => fetch(`${BASE}/shop/status`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
export const shopAsk = (text) => post("/shop/ask", { text });
export const shopOutfit = (recipe) => post("/shop/outfit", recipe);
export const shopSimilar = (itemId, cheaper = false) => post("/shop/similar", { item_id: itemId, cheaper });
export const shopVote = (itemId, value) => post("/shop/vote", { item_id: itemId, value });
export const looks = (q = "", gender = "") => fetch(`${BASE}/shop/looks?${new URLSearchParams({ q, gender })}`)
  .then((r) => { if (!r.ok) throw new Error(`/shop/looks → ${r.status}`); return r.json(); });
/** What a line of text wants. The server answers this from rules in a moment; if it does not, it is stuck
 *  (out of memory, or busy loading a model), and waiting longer only hides that. */
export const route = (text, current) => Promise.race([
  post("/route", { text, current }),
  new Promise((_, no) => setTimeout(() => no(Object.assign(new Error("busy"), { busy: true })), 20000)),
]);
export const house = (name) => fetch(`${BASE}/house/${encodeURIComponent(name)}`)
  .then((r) => { if (!r.ok) throw new Error(`/house → ${r.status}`); return r.json(); });
const bytes = (src) => fetch(src.startsWith("/") ? `${BASE}${src}` : src).then((r) => { if (!r.ok) throw new Error("no picture"); return r.blob(); });
// The same as shopOutfit, for a moodboard with pictures from outside: [{src, role}].
export async function shopPhotos(pictures, recipe) {
  const got = (await Promise.all(pictures.map((p) => bytes(p.src).then((b) => [b, p.role]).catch(() => null)))).filter(Boolean);
  if (!got.length) return shopOutfit(recipe);
  const form = new FormData();
  got.forEach(([b], i) => form.append("files", b, `photo${i}.jpg`));
  form.append("recipe", JSON.stringify({ ...recipe, roles: got.map((g) => g[1]) }));
  const res = await fetch(`${BASE}/shop/look`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`/shop/look → ${res.status}`);
  return res.json();
}
// Pictures of anything: {pictures: [node fields], missing: [sources that did not answer]}
export const inspire = (q = "", source = "all", gender = "", signal) => fetch(`${BASE}/inspire?${new URLSearchParams({ q, source, gender })}`, { signal })
  .then((r) => { if (!r.ok) throw new Error(`/inspire → ${r.status}`); return r.json(); });
// Transparent PNG (data URL) of the subject, or null if there is no clear one.
export async function cutOut(src, what = "figure") {
  const form = new FormData();
  form.append("file", await bytes(src), "picture.jpg"); form.append("what", what);
  const res = await fetch(`${BASE}/cutout`, { method: "POST", body: form });
  if (res.status === 422) return null;
  if (!res.ok) throw new Error(`/cutout → ${res.status}`);
  const blob = await res.blob();
  return new Promise((ok) => { const r = new FileReader(); r.onload = () => ok(r.result); r.readAsDataURL(blob); });
}
export const assetUrl = (path) => `${BASE}${path}`;

// Boards — server-side save/load.
export const listBoards = () => fetch(`${BASE}/boards`).then((r) => (r.ok ? r.json() : []));
export const getBoard = (id) => fetch(`${BASE}/boards/${id}`).then((r) => r.json());
export const saveBoard = (name, state, id = "") => post("/boards", { id, name, state });
export const deleteBoard = (id) => fetch(`${BASE}/boards/${id}`, { method: "DELETE" }).then((r) => r.json());

export async function health() {
  try {
    const res = await fetch(`${BASE}/health`);
    return res.ok ? res.json() : null;
  } catch {
    return null;
  }
}

// The stylist can be told to stop thinking (the stream alone would only stop listening).
export const agentStop = (runId) => post(`/agent/stop/${encodeURIComponent(runId)}`, {}).catch(() => null);

// The person: profile, the taste consultation, what they liked.
export const getProfile = () => fetch(`${BASE}/profile`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
export const saveProfile = (fields) => post("/profile", fields);
export const consult = (seed) => fetch(`${BASE}/taste/consult?${new URLSearchParams(seed == null ? {} : { seed })}`).then((r) => { if (!r.ok) throw new Error(`/taste/consult → ${r.status}`); return r.json(); });
export const tasteStatus = () => fetch(`${BASE}/taste`).then((r) => (r.ok ? r.json() : { votes: 0 })).catch(() => ({ votes: 0 }));
export const forgetTaste = () => fetch(`${BASE}/taste`, { method: "DELETE" }).then((r) => r.json());
export const liked = () => fetch(`${BASE}/shop/liked`).then((r) => { if (!r.ok) throw new Error(`/shop/liked → ${r.status}`); return r.json(); });

// The brand interview.
export const bootstrapQuestions = () => fetch(`${BASE}/bootstrap/questions`).then((r) => (r.ok ? r.json() : []));
export const bootstrap = (answers, full = true) => post("/bootstrap", { answers, full });

// Pictures from the board (data URLs) kept as files by the backend, so a saved board stays small.
export const upload = (data) => post("/uploads", { data }).then((r) => r.url);
