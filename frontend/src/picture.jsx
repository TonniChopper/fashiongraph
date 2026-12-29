// A picture on the board: any photo, whole or cut, with the edge paper would have.
import React, { useEffect, useMemo, useRef, useState } from "react";
import { assetUrl } from "./api.js";
import { outline, pathOf, photo, widthOf } from "./board.js";

export const srcOf = (n) => n.cut || (n.kind === "garment" ? photo(n.item.image) : assetUrl(n.kind === "look" ? n.image : n.src));
export const captionOf = (n) => (n.kind === "garment" ? `${n.item.brand} ${n.item.title}` : n.title || "Your picture");
export const ratioOf = (n) => n.ratio || (n.kind === "look" ? 1.5 : 1.25);

export default function Picture({ node, on, cutting }) {
  const [broken, setBroken] = useState(false);
  const w = widthOf(node), h = w * ratioOf(node), c = node.crop || { x: 0, y: 0, w: 1, h: 1 };
  const path = useMemo(() => pathOf(outline(node, w, h)), [node.id, node.clip, node.edge, w, h]);
  const under = useMemo(() => (node.edge === "torn" ? pathOf(outline(node, w, h, true)) : path), [path, node.edge]);
  const shaped = !node.cut && (node.clip || node.edge === "torn");
  useEffect(() => setBroken(false), [node.src, node.cut]);
  const loaded = (e) => {
    const { naturalWidth: W, naturalHeight: H } = e.currentTarget;
    if (!W) return;
    const r = (H * c.h) / (W * c.w);
    if (Math.abs(r - (node.ratio || 0)) > .01) on.patch(node.id, { ratio: r });
    if (!node.colours) on.seen(node.id);
  };
  return (
    <figure className={`picture ${node.kind} edge-${node.edge || "none"}`} data-cut={!!node.cut} style={{ height: h }}>
      {(node.edge === "paper" || node.edge === "torn") && !node.cut && (
        <svg className="under" width={w} height={h} aria-hidden><path d={under} strokeWidth={node.edge === "torn" ? 0 : 14} /></svg>
      )}
      <div className="photo" style={{ clipPath: shaped ? `path("${path}")` : undefined }}>
        {broken ? <span className="no-photo">{captionOf(node)}</span> : (
          <img src={srcOf(node)} alt={captionOf(node)} draggable={false} onLoad={loaded} onError={() => setBroken(true)}
            style={{ width: w / c.w, height: h / c.h, left: (-c.x * w) / c.w, top: (-c.y * h) / c.h,
              transform: node.flip ? "scaleX(-1)" : undefined, transformOrigin: `${((c.x + c.w / 2) * w) / c.w}px 50%` }} />
        )}
      </div>
      {node.edge === "tape" && <i className="tape" aria-hidden />}
      {cutting && <Scissors key={cutting.mode} mode={cutting.mode} w={w} h={h} done={(pts) => on.snip(node, pts, h)} />}
    </figure>
  );
}

/** Draw around something and it comes off the picture. Several pieces can be cut one after another. */
function Scissors({ mode, w, h, done }) {
  const ref = useRef(null), [pts, setPts] = useState(null);
  const at = (e) => {
    const m = ref.current.getScreenCTM?.();
    if (!m) { const r = ref.current.getBoundingClientRect(); return [(e.clientX - r.left) / (r.width || 1), (e.clientY - r.top) / (r.height || 1)]; }
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());          // right for turned pictures too
    return [Math.max(0, Math.min(1, p.x / w)), Math.max(0, Math.min(1, p.y / h))];
  };
  const shape = pts && (mode === "box" ? [pts[0], [pts[1][0], pts[0][1]], pts[1], [pts[0][0], pts[1][1]]] : pts);
  return (
    <svg ref={ref} className="scissors" width={w} height={h} data-pull
      onPointerDown={(e) => { e.stopPropagation(); e.currentTarget.setPointerCapture?.(e.pointerId); const p = at(e); setPts(mode === "box" ? [p, p] : [p]); }}
      onPointerMove={(e) => pts && setPts(mode === "box" ? [pts[0], at(e)] : [...pts, at(e)])}
      onPointerUp={() => { if (shape && (mode === "box" || shape.length > 6)) done(shape); setPts(null); }}>
      {shape && <path d={pathOf(shape.map(([x, y]) => [x * w, y * h]))} />}
    </svg>
  );
}
