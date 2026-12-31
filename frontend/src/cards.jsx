// Typed-card renderers — each backend card type becomes an editorial tearsheet.
import React, { useState } from "react";
import { mdToHtml } from "./format.js";

const Prose = ({ text }) => <div className="prose" dangerouslySetInnerHTML={{ __html: mdToHtml(text || "") }} />;

/** The first few of a list, and the rest behind "+ n more": cards stay short on the wall. */
function Fold({ items = [], n = 3, render }) {
  const [open, setOpen] = useState(false);
  const shown = open ? items : items.slice(0, n);
  return (
    <>
      {shown.map(render)}
      {items.length > n && <button className="more" onClick={(e) => { e.stopPropagation(); setOpen(!open); }}>{open ? "less" : `+ ${items.length - n} more`}</button>}
    </>
  );
}

const host = (url) => { try { return new URL(url).hostname.replace(/^www\./, ""); } catch { return url; } };

/** Where an answer comes from: one quiet line of sites, never cards of their own. */
function Sources({ urls }) {
  if (!urls?.length) return null;
  return (
    <div className="sources">
      <span className="label">Sources</span>
      {urls.map((u) => (/^https?:/.test(u)
        ? <a key={u} href={u} target="_blank" rel="noreferrer" onPointerDown={(e) => e.stopPropagation()}>{host(u)}</a>
        : <span key={u}>{u}</span>))}
    </div>
  );
}

const KIND = {
  style: "Styling advice",
  brand_dna: "Brand DNA",
  trend: "Trend",
  lineage: "From the knowledge graph",
  look: "Look review",
  answer: "Stylist",
  source: "Source",
  compatibility: "Goes with",
  forecast: "Sales forecast",
  critique: "Stylist's critique",
  direction: "Direction",
};

function Head({ kind, right }) {
  return (
    <div className="head">
      <span className="kicker">
        <span className="tick" />
        <span className="label">{KIND[kind] || kind}</span>
      </span>
      {right}
    </div>
  );
}

function Palette({ palette }) {
  if (!palette?.length) return null;
  return (
    <div className="palette">
      {palette.map((c, i) => {
        const hex = typeof c === "string" ? null : c.hex;
        const name = typeof c === "string" ? c : c.name;
        return (
          <div className="swatch" key={i} style={{ background: hex || "#ccc" }} title={name}>
            <span>{name}</span>
          </div>
        );
      })}
    </div>
  );
}

function StyleCard({ card, on }) {
  return (
    <div className="card">
      <Head kind="style" />
      <div className="body">
        {card.title && <h3>{card.title}</h3>}
        {(card.outfits || []).map((o, i) => (
          <div className="outfit" key={i}>
            <div className="oname">{o.name || `Look ${i + 1}`}</div>
            <ul className="pieces">
              {(o.pieces || []).map((p, j) => (
                <li key={j}>
                  <span className="slot">{p.slot}</span>
                  <span className="item">{p.item}</span>
                </li>
              ))}
            </ul>
            <Palette palette={o.palette} />
            {o.why && <div className="why" style={{ marginTop: 8 }}>{o.why}</div>}
            {on && o.pieces?.length > 0 && (
              <button className="ink-link" onClick={() => on("pieces", { pieces: o.pieces, title: o.name || card.title })}>
                Shop these pieces →
              </button>
            )}
          </div>
        ))}
        {card.tip && (
          <>
            <div className="rule" />
            <p><span className="label" style={{ marginRight: 8 }}>Tip</span>{card.tip}</p>
          </>
        )}
        {card.raw && <p>{card.text}</p>}
      </div>
    </div>
  );
}

function TrendCard({ card }) {
  const score = Number.isFinite(card.score) ? card.score : null;
  return (
    <div className="card">
      <Head kind="trend" right={card.trajectory ? <span className="label">{card.trajectory}</span> : null} />
      <div className="body">
        {card.topic && <h3>{card.topic}</h3>}
        <div className="gauge">
          {score !== null && (
            <div className="score" data-estimate={!card.basis?.length} title={card.basis?.length ? "" : "Nothing behind this number but the model's judgement"}>{score}<small>/100</small></div>
          )}
          <div className="verdict">
            {card.verdict && <div className="v">“{card.verdict}”</div>}
          </div>
        </div>
        {score !== null && <div className="meter"><i style={{ width: `${Math.max(0, Math.min(100, score))}%` }} /></div>}
        {card.basis && <p className="basis">{card.basis.length ? `Based on ${card.basis.join(" and ")}` : "An estimate: no data behind this score"}</p>}
        {card.runway?.values?.length > 0 && (
          <div className="runway">
            <span className="label">On the runway, {card.runway.span}: “{card.runway.concept}” {card.runway.direction}</span>
            <Sparkline values={card.runway.values.map((v) => v - Math.min(...card.runway.values))} />
            {card.runway.lately?.length > 0 && <span className="fine">Lately most at {card.runway.lately.join(", ")}</span>}
          </div>
        )}
        <div className="evidence">
          <div className="for">
            <span className="label">For</span>
            <ul><Fold items={card.evidence_for} n={2} render={(e, i) => <li key={i}>{e}</li>} /></ul>
          </div>
          <div className="against">
            <span className="label">Against</span>
            <ul><Fold items={card.evidence_against} n={2} render={(e, i) => <li key={i}>{e}</li>} /></ul>
          </div>
        </div>
        <Sources urls={card.sources} />
        {card.raw && <p>{card.text}</p>}
      </div>
    </div>
  );
}

function LineageCard({ card }) {
  const groups = card.by_relation || {};
  return (
    <div className="card">
      <Head kind="lineage" />
      <div className="body">
        <h3>{card.entity}</h3>
        <Fold items={Object.entries(groups)} n={3} render={([rel, targets]) => (
          <div className="lineage-group" key={rel}>
            <span className="label lineage-rel">{rel}</span>
            <div className="chips">
              {targets.slice(0, 5).map((t, i) => <span className="chip" key={i}>{t}</span>)}
            </div>
          </div>
        )} />
        {card.unchecked > 0 && <p className="fine">{card.unchecked} statements read in articles are left out: nobody checked them.</p>}
        {!Object.keys(groups).length && card.text && <p>{card.text}</p>}
      </div>
    </div>
  );
}

function BrandCard({ card, on }) {
  const Field = ({ label, children, full }) =>
    children ? (
      <div className={full ? "full" : ""}>
        <dt className="label">{label}</dt>
        <dd>{children}</dd>
      </div>
    ) : null;
  const list = (a) => (Array.isArray(a) ? a.join(" · ") : a);
  return (
    <div className="card">
      <Head kind="brand_dna" />
      <div className="body">
        {card.name && <h3>{card.name}</h3>}
        {card.aesthetic && <p style={{ marginBottom: 10 }}>{card.aesthetic}</p>}
        <Palette palette={card.palette} />
        <dl className="dna-grid">
          <Field label="Values">{list(card.values)}</Field>
          <Field label="Silhouettes">{list(card.silhouettes)}</Field>
          <Field label="Materials">{list(card.signature_materials)}</Field>
          <Field label="References">{list(card.reference_points)}</Field>
          <Field label="Positioning" full>{card.positioning}</Field>
        </dl>
        {card.tagline && <div className="tagline">“{card.tagline}”</div>}
        {card.raw && <p>{card.text}</p>}
        {on && !card.raw && (
          <div className="card-acts">
            <button className="ink-link" onClick={() => on("moodboard", [card.aesthetic, ...(card.palette || []).slice(0, 2).map((c) => c.name || c)].filter(Boolean).join(", "))}>Moodboard of this brand</button>
            <button className="ink-link quiet" onClick={() => on("dress", `outfit ${card.aesthetic || card.name || ""}`)}>Dress me in it</button>
          </div>
        )}
      </div>
    </div>
  );
}

function LookCard({ card }) {
  return (
    <div className="card">
      <Head kind="look"
            right={card.polarising
              ? <span className="label" style={{ color: "#c0392b", border: "1px solid #c0392b", borderRadius: 12, padding: "2px 8px", fontSize: 11 }}>divides opinion</span>
              : null} />
      <div className="body">
        {card.garments?.length > 0 && (
          <div className="chips" style={{ marginBottom: 10 }}>
            {card.garments.map((g, i) => <span className="chip" key={i}>{g}</span>)}
          </div>
        )}
        {card.viewpoints?.length > 0 && (
          <div className="chips" style={{ marginBottom: 10 }}>
            {card.viewpoints.map((v, i) => <span className="chip" key={i} style={{ opacity: 0.75 }}>{v}</span>)}
          </div>
        )}
        {card.occasion_fit?.text && (
          <div className="why" style={{ marginBottom: 10 }}>
            <span className="label" style={{ marginRight: 6 }}>Occasion</span>{card.occasion_fit.text}
          </div>
        )}
        <Prose text={card.review} />
      </div>
    </div>
  );
}

function SourceCard({ card }) {
  let host = card.url;
  try { host = new URL(card.url).hostname.replace(/^www\./, ""); } catch {}
  return (
    <div className="card source-card">
      <Head kind="source" />
      <div className="body">
        <span className="label" style={{ display: "block", marginBottom: 6 }}>{host}</span>
        <a href={card.url} target="_blank" rel="noreferrer">{card.title || card.url}</a>
      </div>
    </div>
  );
}

function AnswerCard({ card }) {
  const [open, setOpen] = useState(false);
  const long = (card.text || "").length > 420;
  return (
    <div className="card answer-card">
      <Head kind="answer" />
      <div className="body">
        {card.title && <h3>{card.title}</h3>}
        <div className={long && !open ? "clamp" : ""}><Prose text={card.text} /></div>
        {long && <button className="more" onClick={(e) => { e.stopPropagation(); setOpen(!open); }}>{open ? "less" : "read all"}</button>}
        <Sources urls={card.sources} />
      </div>
    </div>
  );
}

function CompatibilityCard({ card }) {
  const sugg = card.suggestions || [];
  const max = Math.max(1, ...sugg.map((s) => s.score || 0));
  return (
    <div className="card">
      <Head kind="compatibility"
            right={card.coherence != null ? <span className="label">{card.coherence}/100</span> : null} />
      <div className="body">
        {card.have?.length > 0 && (
          <div className="chips" style={{ marginBottom: 12 }}>
            {card.have.map((h, i) => <span className="chip node-self" key={i}>{h}</span>)}
          </div>
        )}
        {sugg.map((s, i) => (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, margin: "6px 0" }}>
            <span className="item" style={{ minWidth: 120 }}>{s.category}</span>
            <div className="meter" style={{ flex: 1 }}>
              <i style={{ width: `${Math.round((100 * (s.score || 0)) / max)}%` }} />
            </div>
            {s.support != null && <span className="label" style={{ whiteSpace: "nowrap" }}>{s.support}×</span>}
          </div>
        ))}
        {sugg.length === 0 && card.text && <p>{card.text}</p>}
      </div>
    </div>
  );
}

function Sparkline({ values = [], low = [], high = [] }) {
  if (!values.length) return null;
  const W = 320, H = 72, pad = 5;
  const top = Math.max(...values, ...(high.length ? high : values)) || 1;
  const x = (i) => pad + (i * (W - 2 * pad)) / (values.length - 1);
  const y = (v) => H - pad - (v / top) * (H - 2 * pad);
  const line = values.map((v, i) => `${x(i)},${y(v)}`).join(" ");
  const peak = values.indexOf(Math.max(...values));
  const band = low.length && high.length
    ? "M " + high.map((v, i) => `${x(i)},${y(v)}`).join(" L ") +
      " L " + low.map((v, i) => `${x(i)},${y(v)}`).reverse().join(" L ") + " Z"
    : null;
  return (
    <svg className="spark" viewBox={`0 0 ${W} ${H}`} width="100%" height={H} style={{ color: "var(--accent, #c0392b)" }}>
      {band && <path d={band} fill="currentColor" opacity="0.12" />}
      <polyline points={line} fill="none" stroke="currentColor" strokeWidth="2" />
      <circle cx={x(peak)} cy={y(values[peak])} r="3" fill="currentColor" />
    </svg>
  );
}

function ForecastCard({ card }) {
  const attrs = card.attributes || {};
  const desc = Object.values(attrs).filter(Boolean).join(" · ");
  return (
    <div className="card">
      <Head kind="forecast"
            right={card.confidence ? <span className="label">conf: {card.confidence}</span> : null} />
      <div className="body">
        {desc && <h3 style={{ marginBottom: 10 }}>{desc}</h3>}
        <Sparkline values={card.trajectory} low={card.band_low} high={card.band_high} />
        <div className="chips" style={{ marginTop: 10 }}>
          {card.demand && <span className="chip">demand: {card.demand}</span>}
          {card.volume_index != null && <span className="chip">vol {card.volume_index}/100</span>}
          {card.shape && <span className="chip">{card.shape}</span>}
          {card.peak_week != null && <span className="chip">peak wk {card.peak_week + 1}</span>}
        </div>
        {card.n_support != null && (
          <div className="why" style={{ marginTop: 8 }}>based on {card.n_support} similar past products</div>
        )}
      </div>
    </div>
  );
}

/** A stylist's review of one thing on the wall: a score, what works, and changes that can be made with one press. */
function CritiqueCard({ card, on }) {
  const [done, setDone] = useState({});
  const label = (a) => ({ swap: "Swap it", refine: "Change it", pin: "Pin pictures", dress: "Dress me so" }[a?.do] || "Do it");
  return (
    <div className="card critique">
      <Head kind="critique" right={card.seen === false ? <span className="label" title="The vision model did not see the pictures">from the description</span> : null} />
      <div className="body">
        <div className="gauge">
          {card.score != null && <div className="score">{card.score}<small>/10</small></div>}
          <div className="verdict"><div className="v">{card.verdict}</div></div>
        </div>
        {card.works?.length > 0 && (
          <>
            <span className="label">What works</span>
            <ul className="works">{card.works.map((w, i) => <li key={i}>{w}</li>)}</ul>
          </>
        )}
        {card.improve?.length > 0 && (
          <>
            <span className="label">What I would change</span>
            <ul className="improve">
              {card.improve.map((m, i) => (
                <li key={i}>
                  <div><b>{m.change}</b>{m.why && <span className="why"> {m.why}</span>}</div>
                  {on && m.action && <button className="ink-link quiet" disabled={done[i]} onClick={(e) => { e.stopPropagation(); setDone({ ...done, [i]: true }); on("act", m.action); }}>{done[i] ? "Done" : label(m.action)}</button>}
                </li>
              ))}
            </ul>
          </>
        )}
        {card.facts?.length > 0 && <p className="fine">{card.facts.join("; ")}.</p>}
        {card.occasion && <p className="fine"><span className="label">Best for </span>{card.occasion}</p>}
      </div>
    </div>
  );
}

/** A moodboard's direction: what it says, its palette, the pieces and moves that wear it. */
function DirectionCard({ card, on }) {
  return (
    <div className="card direction">
      <Head kind="direction" />
      <div className="body">
        <h3>{card.name}</h3>
        {card.summary && <p>{card.summary}</p>}
        <Palette palette={card.palette} />
        {card.mood?.length > 0 && <div className="chips" style={{ margin: "10px 0" }}>{card.mood.map((m) => <span className="chip" key={m}>{m}</span>)}</div>}
        {card.pieces?.length > 0 && (
          <ul className="pieces">{card.pieces.map((p, i) => <li key={i}><span className="slot">{p.slot}</span><span className="item">{p.item}</span></li>)}</ul>
        )}
        {card.moves?.length > 0 && <><div className="rule" /><Fold items={card.moves} n={2} render={(m, i) => <p key={i} className="move">{m}</p>} /></>}
        {card.seen?.length > 0 && <p className="fine">Read from its pictures: {card.seen.slice(0, 5).join(", ")}</p>}
        {on && (
          <div className="card-acts">
            {card.pieces?.length > 0 && <button className="ink-link" onClick={() => on("pieces", { pieces: card.pieces, title: card.name })}>Shop these pieces</button>}
            {card.add?.[1] && <button className="ink-link quiet" onClick={() => on("act", { do: "pin", on: card.target, q: card.add[1], n: 2 })}>More pictures</button>}
          </div>
        )}
      </div>
    </div>
  );
}

export const CARD_WIDTH = {
  style: 400, brand_dna: 400, trend: 380, lineage: 340, look: 400, answer: 360, source: 280, compatibility: 360, forecast: 360,
  critique: 380, direction: 400,
};

/** ``on(action, data)`` asks the canvas for something (only "pieces" for now). */
export function CardView({ card, on }) {
  switch (card.type) {
    case "style": return <StyleCard card={card} on={on} />;
    case "trend": return <TrendCard card={card} />;
    case "lineage": return <LineageCard card={card} />;
    case "brand_dna": return <BrandCard card={card} on={on} />;
    case "look": return <LookCard card={card} />;
    case "source": return <SourceCard card={card} />;
    case "compatibility": return <CompatibilityCard card={card} />;
    case "forecast": return <ForecastCard card={card} />;
    case "critique": return <CritiqueCard card={card} on={on} />;
    case "direction": return <DirectionCard card={card} on={on} />;
    default: return <AnswerCard card={card} />;
  }
}
