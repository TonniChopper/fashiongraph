// Shopping cards: a grid of real garments, and a whole outfit with a swap per slot.
import React, { useState } from "react";
import { Head } from "./cards.jsx";
import { assetUrl } from "./api.js";

const eur = (n) => `${Math.round(n).toLocaleString("en")} €`;
const day = (iso) => (iso ? new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short" }) : "");
const daysOld = (iso) => (iso ? Math.floor((Date.now() - new Date(iso)) / 864e5) : 0);

/** The options in place right now (`picks` holds the swaps). */
const chosen = (card) => (card.slots || []).map((s) => s.options[card.picks?.[s.slot + s.label] || 0]);

/** One line for the chat rail. */
export function shopLine(card) {
  if (card.type === "outfit" && card.slots?.length) {
    const after = card.reference ? ` After ${card.reference.title}.` : "";
    return `**${card.title}** — ${card.slots.length} pieces, ${eur(card.total)}.${after} ${card.note || ""}`;
  }
  if (card.items?.length) return `**${card.title}** — ${card.items.length} pieces, from ${eur(Math.min(...card.items.map((i) => i.price)))}. ${card.note || ""}`;
  return card.note || "Nothing in stock for that.";
}

function Seen({ iso }) {
  const old = daysOld(iso);
  return (
    <span className="label seen" data-old={old > 7} title={old > 7 ? `Last scraped ${old} days ago: prices and stock may have changed` : ""}>
      prices {day(iso)}
    </span>
  );
}

function Photo({ src, alt }) {
  const [broken, setBroken] = useState(false);
  if (!src || broken) return <span className="ph">{alt}</span>;
  // no-referrer: several shops refuse to serve their photos to other sites
  return <img src={src} alt={alt} draggable={false} referrerPolicy="no-referrer" onError={() => setBroken(true)} />;
}

function Garment({ item, label, open, onOpen, onSwap, at, of, kept }) {
  return (
    <figure className="garment" data-open={open} data-vote={item.vote}>
      <div className="frame">
        <button className="shot" onClick={onOpen} aria-expanded={open} aria-label={`${item.brand} ${item.title}, details`}>
          <Photo key={item.image} src={item.image} alt={item.brand} />
        </button>
        {item.off > 0 && <span className="off">−{item.off}%</span>}
        {of > 1 && (
          <div className="swap">
            <button onClick={() => onSwap(-1)} aria-label={`Previous ${label}`}>‹</button>
            <span>{at + 1}/{of}</span>
            <button onClick={() => onSwap(1)} aria-label={`Next ${label}`}>›</button>
          </div>
        )}
      </div>
      <figcaption>
        {label && <span className="label">{label}{kept ? " · yours" : ""}</span>}
        <strong>{item.brand}</strong>
        <span className="t" title={item.title}>{item.title}</span>
        <span className="price">{eur(item.price)}{item.old ? <s>{eur(item.old)}</s> : null}</span>
      </figcaption>
    </figure>
  );
}

function PriceLine({ history }) {
  if (!history || history.length < 3) return null;
  const p = history.map((h) => h[1]);
  const lo = Math.min(...p), hi = Math.max(...p);
  if (lo === hi) return null;
  const pts = p.map((v, i) => `${(i * 116) / (p.length - 1) + 2},${26 - ((v - lo) / (hi - lo)) * 22}`);
  const [x, y] = pts[pts.length - 1].split(",");
  return (
    <svg className="priceline" width="120" height="30" role="img" aria-label={`Price between ${eur(lo)} and ${eur(hi)}`}>
      <polyline points={pts.join(" ")} /><circle cx={x} cy={y} r="2.6" />
    </svg>
  );
}

/** Everything about the opened garment, and what to do with it. */
function Detail({ item, on, vote }) {
  const Vote = ({ value, children, title }) => (
    <button className="vote" data-on={item.vote === value} title={title} aria-label={title} aria-pressed={item.vote === value}
      onClick={() => vote(item, item.vote === value ? 0 : value)}>{children}</button>
  );
  return (
    <div className="detail">
      <div className="what">
        <h4>{item.brand} <em>{item.title}</em></h4>
        {item.about && <p>{item.about}</p>}
        <p className="facts">
          {[item.deal, item.sizes?.length ? `sizes ${item.sizes.slice(0, 8).join(", ")}` : "",
            ...(item.also || []).map((a) => `${eur(a.price)} at ${a.shop}`)].filter(Boolean).join(" · ")}
        </p>
        {item.why?.length > 0 && <p className="shares">Shares {item.why.join(", ")} with the look</p>}
      </div>
      <PriceLine history={item.history} />
      <div className="do">
        <a href={item.url} target="_blank" rel="noreferrer">{eur(item.price)} at {item.shop} ↗</a>
        <button onClick={() => on("around", { item })}>Build an outfit</button>
        <button onClick={() => on("similar", { item })}>More like it</button>
        <button onClick={() => on("cheaper", { item })}>For less</button>
        <span className="votes">
          <Vote value={1} title="More of this in later results">♥</Vote>
          <Vote value={-1} title="Never show this again">✕</Vote>
        </span>
      </div>
    </div>
  );
}

export function ShopCard({ card, on, patch }) {
  const items = card.items || [];
  const open = items.find((i) => i.id === card.open);
  const vote = (item, value) => {
    on("vote", { item, value });
    patch({ items: items.map((i) => (i.id === item.id ? { ...i, vote: value } : i)) });
  };
  return (
    <div className="card shop-card">
      <Head kind="shop" right={<Seen iso={card.as_of} />} />
      <div className="body">
        <h3>{card.title}</h3>
        {card.note && <p className="note">{card.note}</p>}
        <div className="rack" style={{ "--n": 4 }}>
          {items.map((it) => (
            <Garment key={it.id} item={it} open={it.id === card.open} onOpen={() => patch({ open: it.id === card.open ? null : it.id })} />
          ))}
        </div>
        {open && <Detail item={open} on={on} vote={vote} />}
      </div>
    </div>
  );
}

function Budget({ card, total, on }) {
  const [value, setValue] = useState(card.budget || "");
  const over = card.budget && total > card.budget;
  return (
    <form className="budget" onSubmit={(e) => { e.preventDefault(); on("budget", { budget: Number(value) || null }); }}>
      <label className="label" htmlFor={`b${card.title}`}>Budget €</label>
      <input id={`b${card.title}`} inputMode="numeric" placeholder="no limit" value={value} data-over={!!over}
        onChange={(e) => setValue(e.target.value.replace(/\D/g, ""))} />
      {String(value) !== String(card.budget || "") && <button type="submit">Refit</button>}
    </form>
  );
}

export function OutfitCard({ card, on, patch }) {
  const slots = card.slots || [];
  const now = chosen(card);
  const total = now.reduce((a, i) => a + i.price, 0);
  const was = now.reduce((a, i) => a + (i.old || i.price), 0);
  const k = slots.findIndex((s) => s.slot + s.label === card.open);
  const swap = (s, by, more = {}) => {
    const key = s.slot + s.label, n = s.options.length;
    patch({ picks: { ...card.picks, [key]: ((card.picks?.[key] || 0) + by + n) % n }, ...more });
  };
  const vote = (item, value) => {
    on("vote", { item, value });
    const next = slots.map((s) => ({ ...s, options: s.options.map((o) => (o.id === item.id ? { ...o, vote: value } : o)) }));
    if (value < 0 && slots[k].options.length > 1) swap(slots[k], 1, { slots: next });     // disliked: show the next one
    else patch({ slots: next });
  };
  const redo = card.redo || card.again;
  return (
    <div className="card outfit-card">
      <Head kind="outfit" right={<Seen iso={card.as_of} />} />
      <div className="body">
        <h3>{card.title}</h3>
        {card.note && <p className="note">{card.note}</p>}
        <div className={"fitting" + (card.reference ? " with-ref" : "")}>
          {card.reference && (
            <figure className="ref">
              <img src={assetUrl(card.reference.image)} alt={card.reference.title} draggable={false}
                onError={(e) => { e.currentTarget.style.visibility = "hidden"; }} />
              <figcaption><span className="label">After</span>{card.reference.title}</figcaption>
            </figure>
          )}
          <div className="rack" style={{ "--n": card.reference ? 3 : 4 }}>
            {slots.map((s, i) => {
              const key = s.slot + s.label;
              return (
                <Garment key={key} item={now[i]} label={s.label} kept={s.kept} at={card.picks?.[key] || 0} of={s.options.length}
                  open={i === k} onOpen={() => patch({ open: i === k ? null : key })} onSwap={(by) => swap(s, by)} />
              );
            })}
          </div>
        </div>
        {k >= 0 && <Detail item={now[k]} on={on} vote={vote} />}
        {slots.length > 0 || card.budget ? (
          <div className="till">
            <div className="sum" data-over={!!card.budget && total > card.budget}>{eur(total)}{was > total && <s>{eur(was)}</s>}</div>
            {redo && <Budget key={card.budget || 0} card={card} total={total} on={on} />}
            {card.again && <button className="ink-link" onClick={() => on("another")}>Another look →</button>}
          </div>
        ) : null}
      </div>
    </div>
  );
}

/** What the shops say about a house, on its lineage card. */
export function MarketBlock({ market, entity, on }) {
  if (!market) return null;
  const pos = (v) => `${(100 * Math.log(v / market.low)) / Math.max(0.01, Math.log(market.high / market.low))}%`;
  return (
    <div className="market">
      <div className="market-head"><span className="label">In the shops now</span><Seen iso={market.as_of} /></div>
      <p><b>{market.items}</b> pieces, mostly {market.kinds.slice(0, 3).join(", ")}; {Math.round(market.on_sale * 100)}% reduced by a fifth or more</p>
      <div className="range"><i style={{ left: pos(market.median) }} /></div>
      <div className="range-n"><span>{eur(market.low)}</span><b>typically {eur(market.median)}</b><span>{eur(market.high)}</span></div>
      <button className="ink-link" onClick={() => on("ask", { text: entity })}>Shop {entity} →</button>
      <button className="ink-link" onClick={() => on("ask", { text: `an outfit like ${entity}` })}>Its spirit, other labels →</button>
    </div>
  );
}
