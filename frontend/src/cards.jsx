// Typed-card renderers — each backend card type becomes an editorial tearsheet.
import React from "react";
import { mdToHtml } from "./format.js";
import { MarketBlock, OutfitCard, ShopCard } from "./shop.jsx";

const Prose = ({ text }) => <div className="prose" dangerouslySetInnerHTML={{ __html: mdToHtml(text || "") }} />;

const KIND = {
  style: "Styling",
  brand_dna: "Brand DNA",
  trend: "Trend Report",
  lineage: "Lineage",
  look: "Look Review",
  answer: "Note",
  source: "Source",
  compatibility: "Goes With",
  forecast: "Sales Forecast",
  shop: "In the shops",
  outfit: "Shop the look",
};

export function Head({ kind, right }) {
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
        {card.topic && <h3 style={{ marginBottom: 10 }}>{card.topic}</h3>}
        <div className="gauge">
          {score !== null && (
            <div className="score">{score}<small>/100</small></div>
          )}
          <div className="verdict">
            {card.verdict && <div className="v">“{card.verdict}”</div>}
          </div>
        </div>
        {score !== null && <div className="meter"><i style={{ width: `${Math.max(0, Math.min(100, score))}%` }} /></div>}
        <div className="evidence">
          <div className="for">
            <span className="label">For</span>
            <ul>{(card.evidence_for || []).map((e, i) => <li key={i}>{e}</li>)}</ul>
          </div>
          <div className="against">
            <span className="label">Against</span>
            <ul>{(card.evidence_against || []).map((e, i) => <li key={i}>{e}</li>)}</ul>
          </div>
        </div>
        {card.raw && <p>{card.text}</p>}
      </div>
    </div>
  );
}

function LineageCard({ card, on }) {
  const groups = card.by_relation || {};
  return (
    <div className="card">
      <Head kind="lineage" />
      <div className="body">
        <div className="chips" style={{ marginBottom: 12 }}>
          <span className="chip node-self">{card.entity}</span>
        </div>
        <MarketBlock market={card.market} entity={card.entity} on={on} />
        {Object.entries(groups).map(([rel, targets]) => (
          <div className="lineage-group" key={rel}>
            <span className="label lineage-rel">{rel}</span>
            <div className="chips">
              {targets.map((t, i) => <span className="chip" key={i}>{t}</span>)}
            </div>
          </div>
        ))}
        {!Object.keys(groups).length && card.text && <p>{card.text}</p>}
      </div>
    </div>
  );
}

function BrandCard({ card }) {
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
  return (
    <div className="card answer-card">
      <Head kind="answer" />
      <div className="body"><Prose text={card.text} /></div>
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

export const CARD_WIDTH = {
  style: 340, brand_dna: 360, trend: 360, lineage: 320,
  look: 340, answer: 320, source: 260, compatibility: 340, forecast: 340,
  shop: 640, outfit: 744,
};

const CARD_HEIGHT = {
  style: 340, brand_dna: 320, trend: 280, lineage: 240, look: 260, answer: 150, source: 96,
  image: 300, text: 150, sketch: 400, starter: 150, compatibility: 260, forecast: 240,
};
/** Expected height of a card, used to lay cards out before they are measured. */
export function cardHeight(type, card) {
  if (type === "shop") return 150 + 262 * Math.max(1, Math.ceil((card?.items?.length || 0) / 4));
  if (type === "outfit") return 210 + 296 * Math.max(1, Math.ceil((card?.slots?.length || 0) / (card?.reference ? 3 : 4)));
  if (type === "lineage" && card?.market) return 370;
  return CARD_HEIGHT[type] || 180;
}

/** Height of a canvas node: measured once it is on screen, expected before that. */
export const nodeHeight = (n) =>
  document.getElementById(`node-${n.id}`)?.offsetHeight || n.h || cardHeight(n.type || n.kind, n.card);

/** ``on(action, data)`` runs a shopping action, ``patch(fields)`` changes the card in place. */
export function CardView({ card, on, patch }) {
  switch (card.type) {
    case "style": return <StyleCard card={card} on={on} />;
    case "trend": return <TrendCard card={card} />;
    case "lineage": return <LineageCard card={card} on={on} />;
    case "shop": return <ShopCard card={card} on={on} patch={patch} />;
    case "outfit": return <OutfitCard card={card} on={on} patch={patch} />;
    case "brand_dna": return <BrandCard card={card} />;
    case "look": return <LookCard card={card} />;
    case "source": return <SourceCard card={card} />;
    case "compatibility": return <CompatibilityCard card={card} />;
    case "forecast": return <ForecastCard card={card} />;
    default: return <AnswerCard card={card} />;
  }
}
