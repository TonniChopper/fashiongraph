// What can lie on the board. Pictures are bare pictures; only things with controls get a sheet of paper.
import React, { useEffect, useRef, useState } from "react";
import { CardView } from "./cards.jsx";
import { assetUrl } from "./api.js";
import Picture from "./picture.jsx";
import { brief, day, eur, isDark, photo } from "./board.js";

/** A picture that can be pulled onto the board; a plain click runs *onTap*. */
export function Pull({ payload, onTap, on, className = "", label, children }) {
  return (
    <button type="button" className={`pull ${className}`} aria-label={label} data-pull
      onPointerDown={(e) => on.pull(e, payload)}
      onClick={(e) => { if (!on.pulled()) onTap?.(e); }}>
      {children}
    </button>
  );
}

export function GarmentPhoto({ item, width = 600 }) {
  const [broken, setBroken] = useState(false);
  useEffect(() => setBroken(false), [item.image]);
  if (!item.image || broken) return <span className="no-photo">{item.brand}</span>;
  // no-referrer: several shops refuse to serve their photos to other sites
  return <img src={photo(item.image, width)} alt="" draggable={false} referrerPolicy="no-referrer" onError={() => setBroken(true)} />;
}

function Price({ item }) {
  return <span className="price">{eur(item.price)}{item.old ? <s>{eur(item.old)}</s> : null}</span>;
}

/** A garment inside an outfit or a rack. */
function Tile({ item, label, on, onOpen, open, hint }) {
  return (
    <figure className="tile" data-open={open} data-vote={item.vote}>
      <Pull className="shot" payload={{ kind: "garment", item }} on={on} onTap={onOpen} label={`${label || ""} ${item.brand} ${item.title}`}>
        <GarmentPhoto item={item} />
      </Pull>
      <figcaption>
        <span className="row"><strong>{item.brand || "Unnamed"}</strong><Price item={item} /></span>
        <span className="row"><span className="what">{label ? `${label} · ` : ""}{item.title}</span>
          {hint && <button className="link" onClick={onOpen}>{hint}</button>}</span>
      </figcaption>
    </figure>
  );
}

const Chip = ({ children, onRemove, title }) => (
  <span className="chip">{children}<button onClick={onRemove} aria-label={`Remove: ${title}`}>×</button></span>
);

const MAX = 3000;
// The slider is finer where outfits are: 100–3000 € on a square scale, the right end is "no limit".
const toEur = (v) => (v >= 100 ? null : Math.round((100 + (MAX - 100) * (v / 100) ** 2) / 10) * 10);
const toSlide = (b) => (b ? Math.min(99, 100 * Math.sqrt(Math.max(0, b - 100) / (MAX - 100))) : 100);

function Budget({ value, onChange, id }) {
  const [v, setV] = useState(toSlide(value));
  const timer = useRef(0);
  useEffect(() => setV(toSlide(value)), [value]);
  const slide = (x) => { setV(x); clearTimeout(timer.current); timer.current = setTimeout(() => onChange(toEur(x)), 140); };
  return (
    <div className="budget">
      <label htmlFor={`b${id}`}>Budget <b>{toEur(v) ? eur(toEur(v)) : "no limit"}</b></label>
      <input id={`b${id}`} type="range" min="0" max="100" step="0.5" value={v} style={{ "--at": `${v}%` }}
        aria-valuetext={toEur(v) ? eur(toEur(v)) : "no limit"} onChange={(e) => slide(Number(e.target.value))} />
    </div>
  );
}

export const totalOf = (card) => (card?.slots || []).reduce((a, s) => a + s.options[0].price, 0);

function OutfitNode({ node, on, sources, detail }) {
  const { card, fit } = node;
  const slots = card?.slots || [], total = totalOf(card);
  const was = slots.reduce((a, s) => a + (s.options[0].old || s.options[0].price), 0);
  const set = (change) => on.refit(node.id, change);
  const over = fit.budget && total > fit.budget ? total - fit.budget : 0;
  const drop = (o, k) => Object.fromEntries(Object.entries(o).filter(([i]) => i !== k));
  const fed = sources.filter((s) => s.kind !== "frame");
  const from = sources.length ? "" : card?.reference?.title;
  const canFit = sources.length > 0 || !!node.recipe;
  const single = fed.length === 1 && fed[0].kind === "look" && sources.length === 1;
  return (
    <section className="sheet outfit" data-busy={!!node.busy} aria-busy={!!node.busy}>
      <header>
        <div>
          <h2>{card?.title || "New outfit"}</h2>
          {from && <p>After {brief(from)}</p>}
          {!from && fed.length > 1 && <p>Fitted from {fed.length} things on your board: their clothes, colours and mood. It follows when they change.</p>}
        </div>
        <output className="total" data-over={over > 0}>{slots.length ? eur(total) : "…"}{was > total && <s>{eur(was)}</s>}</output>
      </header>
      {canFit && (
        <div className="controls">
          <Budget value={fit.budget} id={node.id} onChange={(budget) => set({ budget })} />
          <div className="seg" role="group" aria-label="For whom">
            {[["women", "Women"], ["men", "Men"]].map(([g, name]) => (
              <button key={g} aria-pressed={(fit.gender || card?.gender) === g} onClick={() => set({ gender: g, pins: [] })}>{name}</button>
            ))}
          </div>
          {single && <button className="btn" onClick={() => on.another(node.id)}>Another {sources[0].title.split(" — ")[0]} look</button>}
          {slots.length > 1 && <button className="btn" onClick={() => on.layOut(node.id)}>Lay it out as a collage</button>}
        </div>
      )}
      <div className="chips">
        {Object.entries(fit.colours).map(([s, c]) => <Chip key={s} title={c} onRemove={() => set({ colours: drop(fit.colours, s) })}>{s === "all" ? `all ${c}` : `${c} ${s}`}</Chip>)}
        {fit.without.map((s) => <Chip key={s} title={s} onRemove={() => set({ without: fit.without.filter((x) => x !== s) })}>no {s}</Chip>)}
        {fit.mood && <Chip title={fit.mood} onRemove={() => set({ mood: "" })}>more {fit.mood}</Chip>}
        {fit.avoid && <Chip title={fit.avoid} onRemove={() => set({ avoid: "" })}>less {fit.avoid}</Chip>}
      </div>
      {over > 0 && <p className="warn">{eur(over)} over budget. <button className="link" onClick={() => set({})}>Refit the rest</button></p>}
      {(node.error || card?.note) && <p className="remark">{node.error || card.note}</p>}
      <div className="tiles">
        {slots.map((s) => (
          <Tile key={s.slot + s.label} item={s.options[0]} label={s.label} on={on} hint={s.options.length > 1 ? "Swap" : ""}
            open={detail?.node === node.id && detail.slot === s.slot + s.label}
            onOpen={() => on.detail({ node: node.id, slot: s.slot + s.label })} />
        ))}
        {!slots.length && node.busy && [0, 1, 2, 3].map((i) => <div className="tile ghost" key={i} />)}
      </div>
      {card?.as_of && <footer>Prices seen {day(card.as_of)}. Pull any piece out onto the board.</footer>}
    </section>
  );
}

function RackNode({ node, on, detail }) {
  const { card } = node;
  return (
    <section className="sheet rack">
      <header><div><h2>{card.title}</h2>{card.note && <p>{card.note}</p>}</div></header>
      <div className="tiles">
        {(card.items || []).map((it) => (
          <Tile key={it.id} item={it} on={on} open={detail?.node === node.id && detail.item === it.id}
            onOpen={() => on.detail({ node: node.id, item: it.id })} />
        ))}
      </div>
      {card.as_of && <footer>Prices seen {day(card.as_of)}. Pull any piece out onto the board.</footer>}
    </section>
  );
}

function Directors({ list }) {
  if (!list.length) return null;
  const now = new Date().getFullYear(), first = Math.max(list[0].start, now - 80), span = now - first || 1;
  const rows = [];                                   // people who overlap get their own line
  for (const d of list) {
    const from = Math.max(d.start, first), to = d.end || now;
    let r = rows.findIndex((x) => x <= from);
    if (r < 0) r = rows.push(0) - 1;
    rows[r] = to;
    d.row = r; d.left = (100 * (from - first)) / span; d.width = (100 * Math.max(1, to - from)) / span;
  }
  return (
    <div className="directors">
      <h3>Who designed it</h3>
      <div className="line" style={{ height: rows.length * 14 }}>
        {list.map((d, i) => <i key={i} title={`${d.name}, ${d.start}–${d.end || "now"}`} data-now={!d.end}
          style={{ left: `${d.left}%`, width: `calc(${d.width}% - 2px)`, top: d.row * 14 }} />)}
      </div>
      <p>{list.map((d, i) => <span key={i}><b>{d.name}</b> {d.start}–{d.end || "now"}</span>)}</p>
    </div>
  );
}

function HouseNode({ node, on }) {
  const h = node.page, m = h.market;
  const facts = [h.city, h.founders.length && `founded by ${h.founders.join(" and ")}`, h.group && `part of ${h.group}`].filter(Boolean).join(" · ");
  return (
    <section className="sheet house">
      <header><div><h2>{h.name}</h2><p>{facts}</p></div>
        <div className="acts">
          {h.decades.length > 0 && <button className="btn primary" onClick={() => on.say(`an outfit like ${h.name}`)}>Dress me like this</button>}
          {m && <button className="btn" onClick={() => on.shop(h.name)}>Shop {h.name}</button>}
        </div>
      </header>
      {h.signature.length > 0 && <p className="lead">Shows more {h.signature.slice(0, 5).join(", ")} than other houses.</p>}
      {m && <p>In the shops now: {m.items} pieces, typically {eur(m.median)}; most cost {eur(m.low)} to {eur(m.high)}.</p>}
      <Directors list={h.directors.map((d) => ({ ...d }))} />
      {h.decades.map((d) => (
        <div className="decade" key={d.period}>
          <div><h3>{d.period}</h3><p>{d.words.join(", ")}</p></div>
          <div className="strip">
            {d.looks?.map((l) => (
              <Pull key={l.look} payload={{ kind: "look", ...l }} on={on} label={`Pin ${l.title}`} onTap={() => on.pin({ kind: "look", ...l })}>
                <img src={assetUrl(l.image)} alt="" draggable={false} />
              </Pull>
            ))}
          </div>
        </div>
      ))}
      <footer>
        Facts from Wikidata and checked tables; style words measured on runway photos.
        {h.unchecked > 0 && ` ${h.unchecked} statements read in articles are left out.`}
        {" "}<button className="link" onClick={() => on.ask(`Tell me about ${h.name}: what defines its style?`, node.id)}>Ask the stylist about {h.name}</button>
      </footer>
    </section>
  );
}

function TextNode({ node, on }) {
  const ref = useRef(null);
  const grow = () => { const t = ref.current; if (t) { t.style.height = "auto"; t.style.height = `${t.scrollHeight}px`; } };
  useEffect(() => { if (node.editing) { grow(); ref.current?.focus(); ref.current?.select(); } }, [node.editing]);
  const look = { className: `words ${node.style || "headline"}`, style: { fontSize: node.size || (node.style === "plain" ? 18 : 40) } };
  if (!node.editing) return <div {...look}>{node.text || "Double-click to write"}</div>;
  return (
    <textarea ref={ref} {...look} rows={1} value={node.text} placeholder="A word, a mood…" aria-label="Text"
      onChange={(e) => { on.patch(node.id, { text: e.target.value }); grow(); }} onBlur={() => on.patch(node.id, { editing: false })}
      onKeyDown={(e) => { if (e.key === "Escape") e.currentTarget.blur(); }} />
  );
}

function ColourNode({ node, on }) {
  return (
    <div className="paint">
      <span style={{ background: node.hex }} />
      <label title="Double-click to change">{node.hex.toUpperCase()}
        <input type="color" value={node.hex} tabIndex={-1} aria-label="Colour" onChange={(e) => on.patch(node.id, { hex: e.target.value })} /></label>
    </div>
  );
}

function SketchNode({ node, on }) {
  const ref = useRef(null);
  const [draft, setDraft] = useState(null);
  const W = 300, H = 400;
  const at = (e) => { const r = ref.current.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H]; };
  const path = (s) => s.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
  const empty = !(node.strokes || []).length && !draft;
  return (
    <div className="sheet sketch">
      <div className="grip">Sketch</div>
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} data-pull
        onPointerDown={(e) => { e.currentTarget.setPointerCapture?.(e.pointerId); setDraft([at(e)]); }}
        onPointerMove={(e) => draft && setDraft((d) => [...d, at(e)])}
        onPointerUp={() => { if (draft?.length > 1) on.patch(node.id, { strokes: [...(node.strokes || []), draft] }); setDraft(null); }}>
        {(node.strokes || []).map((s, i) => <path key={i} d={path(s)} />)}
        {draft && <path d={path(draft)} />}
        {empty && <text x={W / 2} y={H / 2}>Draw a silhouette</text>}
      </svg>
    </div>
  );
}

export const PAPERS = { white: "#ffffff", bone: "#efebe2", news: "#dedad0", kraft: "#c7a77c", slate: "#33383b", black: "#121414" };

function FrameNode({ node, on, empty }) {
  const paper = PAPERS[node.paper] || node.paper || "#ffffff";
  return (
    <div className={`frame paper-${node.paper in PAPERS ? node.paper : "own"}`} data-dark={isDark(paper)} style={{ height: node.h, backgroundColor: paper }}>
      <input className="frame-name" value={node.name} aria-label="Moodboard name" placeholder="Name this mood" onChange={(e) => on.patch(node.id, { name: e.target.value })} />
      {empty && <p>Drop, paste or pull in anything that feels right: photos, places, paintings, colours, words, clothes.</p>}
      <span className="resize" onPointerDown={(e) => on.resize(e, node)} data-pull aria-hidden />
    </div>
  );
}

/** The brand interview, as a sheet on the board: ten questions, answer what you like, the rest is proposed. */
function InterviewNode({ node, on }) {
  const qs = node.questions || [];
  const answers = node.answers || {};
  const filled = qs.filter((q) => (answers[q.id] || "").trim()).length;
  return (
    <div className="card interview">
      <div className="head"><span className="label">Brand interview</span><span className="label">{filled} of {qs.length}</span></div>
      <h3>{answers.working_name?.trim() || "Your house"}</h3>
      <p className="fine">Answer what you know; the stylist proposes the rest. You get a Brand DNA and a brand book.</p>
      {qs.map((q) => (
        <label key={q.id} className="q">
          <span>{q.prompt}</span>
          <textarea rows={1} value={answers[q.id] || ""} placeholder={q.hint} onPointerDown={(e) => e.stopPropagation()}
            onChange={(e) => on.patch(node.id, { answers: { ...answers, [q.id]: e.target.value } })} />
        </label>
      ))}
      <button className="ink-link" disabled={!filled || node.busy} onClick={() => on.bootstrap(node.id)}>
        {node.busy ? "Designing the brand…" : "Create the brand"}
      </button>
      {node.error && <p className="fine warn">{node.error}</p>}
    </div>
  );
}

export function NodeBody({ node, on, sources, empty, detail, cutting }) {
  switch (node.kind) {
    case "frame": return <FrameNode node={node} on={on} empty={empty} />;
    case "look": case "image": case "garment": return <Picture node={node} on={on} cutting={cutting} />;
    case "text": return <TextNode node={node} on={on} />;
    case "colour": return <ColourNode node={node} on={on} />;
    case "sketch": return <SketchNode node={node} on={on} />;
    case "outfit": return <OutfitNode node={node} on={on} sources={sources} detail={detail} />;
    case "rack": return <RackNode node={node} on={on} detail={detail} />;
    case "house": return <HouseNode node={node} on={on} />;
    case "interview": return <InterviewNode node={node} on={on} />;
    default: return <CardView card={node.card || {}} on={(what, data) => (what === "pieces" ? on.pieces(node.id, data) : on.cardAct?.(node.id, what, data))} />;
  }
}
