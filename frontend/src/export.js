// A moodboard as one PNG, drawn from the same data as on screen, at twice the size.
import { assetUrl } from "./api.js";
import { heightOf, isDark, loadImage, outline, readable, widthOf } from "./board.js";
import { PAPERS } from "./nodes.jsx";
import { srcOf } from "./picture.jsx";

const FONT = { headline: (s) => `600 ${s}px "Bodoni Moda", Didot, serif`, plain: (s) => `400 ${s}px Archivo, sans-serif`, clipping: (s) => `700 ${s}px Archivo, sans-serif` };
const trace = (g, pts) => { g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.closePath(); };
const shadow = (g, on) => { g.shadowColor = on ? "rgba(18,20,20,.28)" : "transparent"; g.shadowBlur = on ? 22 : 0; g.shadowOffsetY = on ? 8 : 0; };

function lines(g, text, width) {
  const out = [];
  for (const part of text.split("\n")) {
    let line = "";
    for (const word of part.split(" ")) {
      if (line && g.measureText(`${line} ${word}`).width > width) { out.push(line); line = word; } else line = line ? `${line} ${word}` : word;
    }
    out.push(line);
  }
  return out;
}

async function paint(g, n, dark) {
  const w = widthOf(n), h = heightOf(n);
  if (n.kind === "colour") {
    shadow(g, true); g.fillStyle = "#fff"; g.fillRect(0, 0, w, h); shadow(g, false);
    g.fillStyle = n.hex; g.fillRect(0, 0, w, h - 26);
    g.fillStyle = "#565c5d"; g.font = FONT.plain(12); g.fillText(n.hex.toUpperCase(), 8, h - 9);
  } else if (n.kind === "text") {
    const size = n.size || (n.style === "plain" ? 18 : 40), step = size * (n.style === "plain" ? 1.4 : 1.12);
    g.font = FONT[n.style || "headline"](size); g.textBaseline = "top";
    lines(g, n.text, w - (n.style === "clipping" ? 24 : 0)).forEach((line, i) => {
      if (n.style === "clipping") { g.fillStyle = "#f4f1e8"; shadow(g, true); g.fillRect(0, i * (step + 8), g.measureText(line).width + 24, step + 6); shadow(g, false); g.fillStyle = "#121414"; g.fillText(line, 12, i * (step + 8) + 6); }
      else { g.fillStyle = dark ? "#fff" : "#121414"; g.fillText(line, 0, i * step + size * .06); }
    });
  } else if (n.kind === "sketch") {
    g.strokeStyle = dark ? "#fff" : "#121414"; g.lineWidth = 2.4; g.lineCap = g.lineJoin = "round";
    for (const s of n.strokes || []) { g.beginPath(); s.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke(); }
  } else {
    const src = n.kind === "garment" && !n.cut ? assetUrl(readable(n.item.image)) : srcOf(n), img = await loadImage(src).catch(() => null);
    if (!img) return;
    const c = n.crop || { x: 0, y: 0, w: 1, h: 1 }, pts = outline(n, w, h);
    const put = () => { g.save(); if (n.flip) { g.translate(w, 0); g.scale(-1, 1); } g.drawImage(img, c.x * img.width, c.y * img.height, c.w * img.width, c.h * img.height, 0, 0, w, h); g.restore(); };
    if (n.cut) {
      if (n.edge === "paper") {                               // the silhouette in white, pushed outwards
        const s = document.createElement("canvas"); s.width = w * 2; s.height = h * 2;
        const k = s.getContext("2d"); k.scale(2, 2); k.drawImage(img, 0, 0, w, h); k.globalCompositeOperation = "source-in"; k.fillStyle = "#fff"; k.fillRect(0, 0, w, h);
        for (let a = 0; a < 16; a++) g.drawImage(s, 6 * Math.cos((a * Math.PI) / 8), 6 * Math.sin((a * Math.PI) / 8), w, h);
      }
      put();
    } else {
      if (n.edge === "paper" || n.edge === "torn") { trace(g, outline(n, w, h, true)); g.lineJoin = "round"; g.lineWidth = 14; g.strokeStyle = g.fillStyle = "#fdfdfb"; shadow(g, true); g.fill(); if (n.edge === "paper") g.stroke(); shadow(g, false); }
      g.save(); trace(g, pts); g.clip();
      if (n.kind === "garment") g.globalCompositeOperation = "multiply";
      put(); g.restore();
    }
    if (n.edge === "tape") { g.save(); g.translate(w / 2, 2); g.rotate(-.06); g.fillStyle = "rgba(233,222,184,.82)"; g.fillRect(-46, -14, 92, 28); g.restore(); }
  }
}

/** PNG (blob URL) of a frame and what lies on it. */
export async function picture(frame, kids) {
  await document.fonts?.ready;
  const c = document.createElement("canvas"), g = c.getContext("2d"), paper = PAPERS[frame.paper] || frame.paper || "#ffffff";
  c.width = frame.w * 2; c.height = frame.h * 2; g.scale(2, 2);
  g.fillStyle = paper; g.fillRect(0, 0, frame.w, frame.h);
  const dark = isDark(paper);
  for (const n of kids) {
    const w = widthOf(n), h = heightOf(n);
    g.save(); g.translate(n.x - frame.x + w / 2, n.y - frame.y + h / 2); g.rotate(((n.rot || 0) * Math.PI) / 180); g.translate(-w / 2, -h / 2);
    await paint(g, n, dark);
    g.restore();
  }
  return new Promise((ok, no) => c.toBlob((b) => (b ? ok(URL.createObjectURL(b)) : no(new Error("empty"))), "image/png"));
}
