// Everything around the board: the runway library, the one input, the garment panel.
import React, { useEffect, useRef, useState } from "react";
import { GarmentPhoto, Pull } from "./nodes.jsx";
import { assetUrl, inspire, liked } from "./api.js";
import { mdToHtml } from "./format.js";
import { brief, day, eur } from "./board.js";

const SOURCES = [["all", "Everything"], ["web", "Web"], ["art", "Art"], ["runway", "Runway"], ["street", "Street"], ["shop", "Clothes"], ["liked", "Liked"]];
const SPARKS = ["wet asphalt", "brutalist stairs", "dried flowers", "chrome", "70s interior", "desert at night", "ballet rehearsal", "old book covers", "sea fog", "neon rain"];

/** The place to find things for the board: pictures of anything, runway, street, art, clothes, one's own photos. */
export function Inspire({ on, search, setSearch, close, addFiles }) {
  const [source, setSource] = useState("all"), [gender, setGender] = useState("");
  const [got, setGot] = useState(null);
  const file = useRef(null), q = search.trim();
  useEffect(() => {
    const stop = new AbortController();
    let tries = 0, timer;
    const load = () => (source === "liked"
      ? liked().then((c) => setGot({ pictures: c.items.filter((i) => !q || `${i.brand} ${i.title}`.toLowerCase().includes(q.toLowerCase())).map((item) => ({ kind: "garment", item })), missing: [], note: c.note }))
      : inspire(q, source, gender, stop.signal).then(setGot))
      .catch((e) => { if (e.name === "AbortError") return; if (++tries < 8) timer = setTimeout(load, 1500); else setGot({ pictures: [], missing: ["all"] }); });
    setGot(null);
    timer = setTimeout(load, q ? 450 : 0);
    return () => { stop.abort(); clearTimeout(timer); };
  }, [q, source, gender]);
  const missing = q ? (got?.missing || []).filter((m) => m === "web" || m === "art" || m === "all") : [];
  return (
    <aside className="library" aria-label="Inspiration">
      <header><h2>Inspiration</h2><button className="icon" onClick={close} aria-label="Close">×</button></header>
      <input type="search" value={search} placeholder="Sea fog, Prada 1990s, velvet…" aria-label="Search for pictures of anything" onChange={(e) => setSearch(e.target.value)} />
      <div className="tabs" role="group" aria-label="Where to look">
        {SOURCES.map(([id, name]) => <button key={id} aria-pressed={source === id} onClick={() => setSource(id)}>{name}</button>)}
      </div>
      {(source === "runway" || source === "shop") && (
        <div className="seg" role="group" aria-label="For whom">
          {[["", "All"], ["women", "Women"], ["men", "Men"]].map(([g, n]) => <button key={n} aria-pressed={gender === g} onClick={() => setGender(g)}>{n}</button>)}
        </div>
      )}
      {!q && <div className="sparks">{SPARKS.map((s) => <button key={s} onClick={() => setSearch(s)}>{s}</button>)}</div>}
      <div className="shelf"><div>
        {!got ? Array.from({ length: 8 }, (_, i) => <span className="ghost" key={i} style={{ height: 120 + ((i * 53) % 90) }} />)
          : (got.pictures || []).map((p, i) => {
            const name = p.kind === "garment" ? `${p.item.brand}, ${eur(p.item.price)}` : p.kind === "look" ? brief(p.title) : p.title;
            return (
              <Pull key={p.src || p.look || p.item?.id || i} payload={p} on={on} label={`Pin ${name}`} onTap={() => on.pin(p)}>
                {p.kind === "garment" ? <GarmentPhoto item={p.item} width={300} />
                  : <img src={assetUrl(p.thumb || p.src || p.image)} alt="" draggable={false} loading="lazy" onError={(e) => { e.currentTarget.closest("button").hidden = true; }} />}
                {(source === "runway" || source === "shop" || source === "liked") && <span>{name}</span>}
              </Pull>
            );
          })}
        {got && !got.pictures?.length && <p>{source === "liked" ? "Nothing liked yet. Press Like on a garment, or take the taste consultation under You." : source === "shop" && !q ? "Type a garment: black loafers, linen shirt…" : ["web", "art"].includes(source) && !q ? "Type anything, or pick a spark above." : `Nothing found for “${q}”. Try other words.`}</p>}
      </div></div>
      {missing.length > 0 && <p className="fine">No answer from {missing.map((m) => ({ web: "the web", art: "the museum", all: "the backend" }[m])).join(" and ")} right now.</p>}
      <footer>
        <button className="btn" onClick={() => file.current.click()}>Add your own photos</button>
        <input ref={file} type="file" accept="image/*" multiple hidden onChange={(e) => { addFiles([...e.target.files]); e.target.value = ""; }} />
        <p>Or paste a picture, or drag one in from any site.</p>
      </footer>
    </aside>
  );
}

/** Adding things that are not pictures. */
export function Dock({ open, toggle, add }) {
  const colour = useRef(null), latest = useRef(add); latest.current = add;
  useEffect(() => {                                     // React reports every step in the picker; the board wants the last one
    const input = colour.current, done = () => latest.current("colour", input.value);
    input.addEventListener("change", done);
    return () => input.removeEventListener("change", done);
  }, []);
  const Item = ({ label, icon, run, pressed }) => <button aria-pressed={pressed} onClick={run}><svg viewBox="0 0 24 24" aria-hidden>{icon}</svg>{label}</button>;
  return (
    <div className="dock" role="toolbar" aria-label="Add to the board">
      <Item label="Inspire" pressed={open} run={toggle} icon={<><circle cx="11" cy="11" r="6.5" /><path d="M16 16l5 5" /></>} />
      <Item label="Board" run={() => add("frame")} icon={<><rect x="3.5" y="4.5" width="17" height="15" /><path d="M7 15l3.5-4 2.5 3 2-2 2.5 3" /></>} />
      <Item label="Text" run={() => add("text")} icon={<path d="M5 6V4.5h14V6M12 4.5v15M9 19.500h6" />} />
      <Item label="Colour" run={() => colour.current.click()} icon={<path d="M12 3.5c4 4.5 6 7.3 6 10.2a6 6 0 01-12 0c0-2.9 2-5.7 6-10.2z" />} />
      <input ref={colour} type="color" defaultValue="#c98a95" tabIndex={-1} aria-hidden />
      <Item label="Draw" run={() => add("sketch")} icon={<path d="M4 20l1-4L16.5 4.5l3 3L8 19z" />} />
      <Item label="Brand" run={() => add("interview")} icon={<><path d="M4 10l8-5 8 5" /><path d="M6 10v8h12v-8" /><path d="M10 18v-4h4v4" /></>} />
    </div>
  );
}

export function AskBar({ onSay, onPhoto, busy, stop, target, dropTarget, messages, notice, hints = [] }) {
  const [text, setText] = useState("");
  const [open, setOpen] = useState(false);
  const [since, setSince] = useState(0);
  const file = useRef(null), end = useRef(null);
  useEffect(() => {
    if (!busy) return setSince(0);
    const t0 = Date.now(), id = setInterval(() => setSince(Math.round((Date.now() - t0) / 1000)), 1000);
    return () => clearInterval(id);
  }, [!!busy]);
  useEffect(() => { end.current?.scrollIntoView?.({ block: "end" }); }, [open, messages.length]);
  const send = (e) => { e.preventDefault(); if (text.trim() && !busy) { onSay(text.trim()); setText(""); } };
  return (
    <div className="ask">
      {open && (
        <div className="talk">
          {messages.map((m, i) => <div key={i} className={m.role} dangerouslySetInnerHTML={{ __html: mdToHtml(m.text) }} />)}
          <span ref={end} />
        </div>
      )}
      <div className="says" role="status" aria-live="polite">
        {busy ? <><span className="dots" aria-hidden><i /><i /><i /></span><span>{busy}{since > 2 ? `, ${since} s` : ""}</span>{stop && <button className="link" onClick={stop}>Stop</button>}</>
          : notice && <><span className="line" dangerouslySetInnerHTML={{ __html: mdToHtml(notice.text) }} />
            {notice.links?.map(([label, run]) => <button className="link" key={label} onClick={run}>{label}</button>)}</>}
      </div>
      {!busy && !text && !open && hints.length > 0 && (
        <div className="hints" aria-label="Things to ask">
          {hints.map((h) => <button key={h} type="button" onClick={() => { setText(h); setTimeout(() => document.querySelector(".ask .field input")?.focus(), 0); }}>{h}</button>)}
        </div>
      )}
      <form onSubmit={send}>
        <button type="button" className="icon" title="Add a photo" aria-label="Add a photo" onClick={() => file.current.click()}>
          <svg width="22" height="22" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="1.5" /><circle cx="8.5" cy="10" r="1.6" /><path d="M4 18l5-5 4 4 3-3 4 4" /></svg>
        </button>
        <input ref={file} type="file" accept="image/*" multiple hidden onChange={(e) => { [...e.target.files].forEach((f) => onPhoto(f)); e.target.value = ""; }} />
        <div className="field">
          {target && <span className="target">Changing: {target}<button type="button" onClick={dropTarget} aria-label="Start something new instead">×</button></span>}
          <input value={text} onChange={(e) => setText(e.target.value)} aria-label="What would you like?"
            placeholder={target ? "all black · no hat · under 500 · warmer" : "moodboard: rainy Berlin · an outfit like Prada for 600 · Chanel"} />
        </div>
        <button className="send" disabled={!text.trim() || !!busy}>Go</button>
      </form>
      {messages.length > 0 && <button className="link past" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Hide the conversation" : "Conversation"}</button>}
    </div>
  );
}

/** One garment up close: why it is here, what could stand in for it, where to buy it. */
export function Detail({ item, options, label, on, close, choose, vote, act }) {
  const box = useRef(null);
  useEffect(() => { box.current?.focus(); }, []);
  const Vote = ({ value, children, title }) => (
    <button className="btn" aria-pressed={item.vote === value} onClick={() => vote(item, item.vote === value ? 0 : value)}>{children}<span className="sr">{title}</span></button>
  );
  const facts = [["Sizes", item.sizes?.join(", ")], ["Discount", item.deal], ["Also at", item.also?.map((a) => `${a.shop} for ${eur(a.price)}`).join(", ")]].filter(([, v]) => v);
  return (
    <aside className="detail" ref={box} tabIndex={-1} aria-label={`${item.brand} ${item.title}`}>
      <button className="icon close" onClick={close} aria-label="Close">×</button>
      <Pull className="shot" payload={{ kind: "garment", item }} on={on} label="Pull onto the board"><GarmentPhoto item={item} width={900} /></Pull>
      <h2>{item.brand}</h2>
      <p className="what">{item.title}</p>
      {item.why?.length > 0 && <p className="why">Shares with the look: <b>{item.why.join(", ")}</b></p>}
      <a className="btn primary" href={item.url} target="_blank" rel="noreferrer">{eur(item.price)}{item.old ? ` instead of ${eur(item.old)}` : ""} at {item.shop}</a>
      {options?.length > 1 && (
        <>
          <h3>Swap the {label.toLowerCase()}</h3>
          <div className="swaps">
            {options.map((o) => (
              <button key={o.id} aria-pressed={o.id === item.id} onClick={() => choose(o)} title={`${o.brand} ${o.title}`}>
                <GarmentPhoto item={o} width={240} /><span>{eur(o.price)}</span>
              </button>
            ))}
          </div>
        </>
      )}
      <div className="acts">
        <button className="btn" onClick={() => act("around", item)}>Build an outfit around it</button>
        <button className="btn" onClick={() => act("similar", item)}>More like it</button>
        <button className="btn" onClick={() => act("cheaper", item)}>For less</button>
        <Vote value={1} title="Show me more like this">{item.vote === 1 ? "Liked" : "Like"}</Vote>
        <Vote value={-1} title="Never show this again">{item.vote === -1 ? "Hidden" : "Hide"}</Vote>
      </div>
      <dl>
        {facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
        {item.about && <div><dt>{item.brand}</dt><dd>{item.about}</dd></div>}
        <div><dt>Seen</dt><dd>{day(item.seen)}</dd></div>
      </dl>
    </aside>
  );
}
