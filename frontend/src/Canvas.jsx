// The board: pan, zoom, move, select, and the red threads that feed one thing into another.
import React, { useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import { NodeBody } from "./nodes.jsx";
import { bounds, boxOf, feeding, frameAt, hug } from "./board.js";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const VIEW = "fg_view_v4";
const stored = () => { try { return JSON.parse(localStorage.getItem(VIEW)); } catch { return null; } };

/** A thread between the facing sides of two boxes. */
function thread(a, b) {
  const right = b.x + b.w / 2 >= a.x + a.w / 2;
  const x1 = right ? a.x + a.w : a.x, x2 = right ? b.x : b.x + b.w;
  const y1 = a.y + a.h / 2, y2 = clamp(y1, b.y + 24, b.y + b.h - 24);
  const pull = Math.max(40, Math.abs(x2 - x1) / 2) * (right ? 1 : -1);
  return { d: `M${x1} ${y1} C${x1 + pull} ${y1} ${x2 - pull} ${y2} ${x2} ${y2}`, x1, y1, x2, y2, mx: (x1 + x2) / 2, my: (y1 + y2) / 2 };
}

export default React.forwardRef(function Canvas({ nodes, edges, selected, select, setNodes, commit, on, link, unlink, dressFrom, actions, dropFile, detail, edge = 0 }, api) {
  const ref = useRef(null);
  const [t, setT] = useState(stored() || { x: 380, y: 110, scale: 0.8 });
  const [wire, setWire] = useState(null);             // a thread being drawn
  const [glide, setGlide] = useState(false);
  const live = useRef(t); live.current = t;
  const all = useRef(nodes); all.current = nodes;

  const world = (cx, cy) => {
    const r = ref.current.getBoundingClientRect(), v = live.current;
    return { x: (cx - r.left - v.x) / v.scale, y: (cy - r.top - v.y) / v.scale };
  };
  const zoomAt = useCallback((k, cx, cy) => {
    const r = ref.current.getBoundingClientRect();
    const px = cx === undefined ? r.width / 2 : cx - r.left, py = cy === undefined ? r.height / 2 : cy - r.top;
    setT((v) => { const scale = clamp(v.scale * k, 0.2, 2.5), q = scale / v.scale; return { scale, x: px - (px - v.x) * q, y: py - (py - v.y) * q }; });
  }, []);
  /** Brings a box into the free part of the screen, never larger than life. */
  const show = (box, inset = { l: 60, r: 60 }) => {
    const r = ref.current.getBoundingClientRect(), w = Math.max(240, r.width - inset.l - inset.r), h = r.height - 90 - 150;
    const scale = clamp(Math.min(w / box.w, h / box.h), 0.35, 1);
    setGlide(true); setTimeout(() => setGlide(false), 450);
    setT({ scale, x: inset.l + (w - box.w * scale) / 2 - box.x * scale, y: 90 + Math.max(0, (h - box.h * scale) / 2) - box.y * scale });
  };
  /** Moves a box out from under a side panel, if it is under one. */
  const peek = (box, inset) => {
    const r = ref.current.getBoundingClientRect(), v = live.current;
    if ((box.x + box.w) * v.scale + v.x > r.width - inset.r || box.x * v.scale + v.x < inset.l - 20) show(box, inset);
  };
  useImperativeHandle(api, () => ({ world, zoomAt, show, peek, scale: () => live.current.scale,
    centre: () => { const r = ref.current.getBoundingClientRect(); return world(r.left + r.width / 2, r.top + r.height / 2); },
    fit: (inset) => all.current.length && show(bounds(all.current), inset) }));

  useEffect(() => { const id = setTimeout(() => { try { localStorage.setItem(VIEW, JSON.stringify(t)); } catch {} }, 250); return () => clearTimeout(id); }, [t]);
  useEffect(() => {
    const el = ref.current;
    const wheel = (e) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) zoomAt(Math.exp(-e.deltaY * 0.01), e.clientX, e.clientY);     // pinch
      else setT((v) => ({ ...v, x: v.x - e.deltaX, y: v.y - e.deltaY }));
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, [zoomAt]);

  /** Follows the pointer until it is released: ``move(dx, dy, event)`` in screen pixels. */
  const follow = (e, move, end) => {
    const sx = e.clientX, sy = e.clientY;
    let far = false;
    const m = (ev) => { far = far || Math.hypot(ev.clientX - sx, ev.clientY - sy) > 4; if (far) move(ev.clientX - sx, ev.clientY - sy, ev); };
    const u = (ev) => { window.removeEventListener("pointermove", m); window.removeEventListener("pointerup", u); window.removeEventListener("pointercancel", u); end?.(far, ev); };
    window.addEventListener("pointermove", m); window.addEventListener("pointerup", u); window.addEventListener("pointercancel", u);
  };

  const background = (e) => {
    if (e.button || e.target.closest(".node, .bar")) return;
    document.activeElement?.blur?.();
    if (e.shiftKey) return;
    const { x, y } = live.current;
    follow(e, (dx, dy) => setT((v) => ({ ...v, x: x + dx, y: y + dy })), (far) => { if (!far) select([]); });
  };

  const grab = (e, n) => {
    if (e.button || e.target.closest("button, a, input, textarea, [data-pull]")) return;
    const ids = selected.includes(n.id) ? selected : [n.id];
    const moving = new Set(ids.flatMap((id) => [id, ...all.current.filter((k) => k.parent === id).map((k) => k.id)]));
    const start = Object.fromEntries(all.current.filter((k) => moving.has(k.id)).map((k) => [k.id, [k.x, k.y]]));
    const before = all.current;
    follow(e, (dx, dy) => {
      const s = live.current.scale;
      setNodes((ns) => ns.map((k) => (start[k.id] ? { ...k, x: start[k.id][0] + dx / s, y: start[k.id][1] + dy / s, enter: false } : k)));
    }, (far) => {
      if (!far) return select(e.shiftKey ? (selected.includes(n.id) ? selected.filter((i) => i !== n.id) : [...selected, n.id]) : [n.id]);
      commit(before);
      setNodes((ns) => {                                // dropped on or pulled off a moodboard
        let out = ns.map((k) => {
          if (!ids.includes(k.id) || ["frame", "outfit", "rack", "house"].includes(k.kind)) return k;
          const b = boxOf(k);
          return { ...k, parent: frameAt(ns, b.x + b.w / 2, b.y + b.h / 2)?.id || null };
        });
        for (const f of new Set(out.filter((k) => ids.includes(k.id) && k.parent).map((k) => k.parent))) if (!ids.includes(f)) out = hug(out, f);
        return out;
      });
    });
  };

  const draw = (e, n) => {
    e.stopPropagation();
    follow(e, (dx, dy, ev) => setWire({ from: n.id, ...world(ev.clientX, ev.clientY) }), (far, ev) => {
      setWire(null);
      const at = world(ev.clientX, ev.clientY);
      const hit = document.elementsFromPoint?.(ev.clientX, ev.clientY).map((x) => x.closest?.(".node")?.id).find((id) => id && id !== n.id);
      if (far && hit) link(n.id, hit);
      else dressFrom([n.id], far ? at : null);         // let go over nothing, or just clicked: a new outfit
    });
  };

  const resize = (e, n) => {
    e.stopPropagation();
    const before = all.current;
    follow(e, (dx, dy) => on.patch(n.id, { w: Math.max(260, n.w + dx / live.current.scale), h: Math.max(200, n.h + dy / live.current.scale) }), (far) => far && commit(before));
  };

  const sel = nodes.filter((n) => selected.includes(n.id));
  const bar = sel.length > 0 && (() => {
    const b = bounds(sel), r = ref.current?.getBoundingClientRect() || { width: 1200 };
    return { left: clamp((b.x + b.w / 2) * t.scale + t.x, edge + 210, r.width - 210), top: Math.max(84, b.y * t.scale + t.y - 14) };
  })();
  const order = [...nodes].sort((a, b) => (b.kind === "frame") - (a.kind === "frame"));
  const box = Object.fromEntries(nodes.map((n) => [n.id, boxOf(n)]));
  /** A moodboard with something on it and no outfit yet: say aloud what the thread is for. */
  const ready = (n) => n.kind === "frame" && nodes.some((k) => k.parent === n.id) && !edges.some((e) => e.a === n.id);
  const from = wire && nodes.find((n) => n.id === wire.from);

  return (
    <main ref={ref} className="canvas" onPointerDown={background} onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => { e.preventDefault(); const at = world(e.clientX, e.clientY); [...e.dataTransfer.files].filter((f) => f.type.startsWith("image/")).forEach((f) => dropFile(f, at)); }}>
      <div className={`world${glide ? " glide" : ""}`} style={{ transform: `translate(${t.x}px, ${t.y}px) scale(${t.scale})` }}>
        {order.map((n) => (
          <div key={n.id} id={n.id} className={`node ${n.kind}-node${n.enter ? " enter" : ""}`} data-selected={selected.includes(n.id)}
            style={{ left: n.x, top: n.y, width: box[n.id].w }} onPointerDown={(e) => grab(e, n)}>
            <NodeBody node={n} on={{ ...on, resize }} detail={detail} sources={n.kind === "outfit" ? feeding(nodes, edges, n.id) : []}
              empty={n.kind === "frame" && !nodes.some((k) => k.parent === n.id)} />
            {!["outfit", "rack", "house"].includes(n.kind) && (
              <button className={`handle${ready(n) ? " wide" : ""}`} title="Pull a thread: to an outfit, or into empty space for a new one"
                aria-label="Dress me from this" onPointerDown={(e) => draw(e, n)}
                onKeyDown={(e) => { if (e.key === "Enter") dressFrom([n.id]); }}>{ready(n) ? "Dress me" : "+"}</button>
            )}
          </div>
        ))}
        <svg className="threads" aria-hidden>
          {edges.map((e) => {
            if (!box[e.a] || !box[e.b]) return null;
            const p = thread(box[e.a], box[e.b]);
            return (
              <g key={e.id} onPointerDown={(ev) => { ev.stopPropagation(); unlink(e.id); }}>
                <title>Click to cut this thread</title>
                <path className="hit" d={p.d} /><path d={p.d} /><circle cx={p.x1} cy={p.y1} r="5" /><circle cx={p.x2} cy={p.y2} r="5" />
                <g className="cut" transform={`translate(${p.mx} ${p.my})`}><circle r="13" /><path d="M-4 -4L4 4M4 -4L-4 4" /></g>
              </g>
            );
          })}
          {from && <path d={thread(box[from.id], { x: wire.x, y: wire.y - 24, w: 1, h: 48 }).d} />}
        </svg>
      </div>
      {bar && actions(sel).length > 0 && (
        <div className="bar" style={bar} role="toolbar" aria-label="Selection">
          {actions(sel).map(([label, run, style]) => <button key={label} className={style} onClick={run}>{label}</button>)}
        </div>
      )}
    </main>
  );
});
