// Everything around the board: the runway library, the one input, the garment panel.
import React, { useEffect, useRef, useState } from "react";
import { GarmentPhoto, Pull } from "./nodes.jsx";
import { assetUrl, looks as fetchLooks } from "./api.js";
import { mdToHtml } from "./format.js";
import { brief, day, eur } from "./board.js";

export function Library({ on, search, setSearch, close }) {
  const [gender, setGender] = useState("women");
  const [list, setList] = useState(null);
  useEffect(() => {
    let stale = false, tries = 0, timer;
    const load = () => fetchLooks(search, gender).then((l) => !stale && setList(l))
      .catch(() => { if (stale) return; if (++tries < 8) timer = setTimeout(load, 1500); else setList("down"); });
    setList(null);
    timer = setTimeout(load, search ? 300 : 0);
    return () => { stale = true; clearTimeout(timer); };
  }, [search, gender]);
  return (
    <aside className="library" aria-label="Runway library">
      <header><h2>Runway</h2><button className="icon" onClick={close} aria-label="Close the library">×</button></header>
      <input type="search" value={search} placeholder="Prada 1990s, black velvet…" aria-label="Search 87,000 runway looks" onChange={(e) => setSearch(e.target.value)} />
      <div className="seg" role="group" aria-label="For whom">
        {[["women", "Women"], ["men", "Men"]].map(([g, n]) => <button key={g} aria-pressed={gender === g} onClick={() => setGender(g)}>{n}</button>)}
      </div>
      <div className="shelf">
        {list === "down" ? <p>The runway archive cannot be read right now.</p>
          : !list ? Array.from({ length: 8 }, (_, i) => <span className="ghost" key={i} />)
            : list.length ? list.map((l) => (
              <Pull key={l.look} payload={{ kind: "look", ...l }} on={on} label={`Pin ${l.title}`} onTap={() => on.pin({ kind: "look", ...l })}>
                <img src={assetUrl(l.image)} alt="" draggable={false} loading="lazy" /><span>{search ? brief(l.title) : l.house}</span>
              </Pull>
            )) : <p>No looks for “{search}”. Try a house, a decade or a fabric.</p>}
      </div>
    </aside>
  );
}

export function AskBar({ onSay, onPhoto, busy, stop, target, dropTarget, messages, notice }) {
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
      <form onSubmit={send}>
        <button type="button" className="icon" title="Add a photo" aria-label="Add a photo" onClick={() => file.current.click()}>
          <svg width="22" height="22" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="1.5" /><circle cx="8.5" cy="10" r="1.6" /><path d="M4 18l5-5 4 4 3-3 4 4" /></svg>
        </button>
        <input ref={file} type="file" accept="image/*" multiple hidden onChange={(e) => { [...e.target.files].forEach((f) => onPhoto(f)); e.target.value = ""; }} />
        <div className="field">
          {target && <span className="target">Changing: {target}<button type="button" onClick={dropTarget} aria-label="Start something new instead">×</button></span>}
          <input value={text} onChange={(e) => setText(e.target.value)} aria-label="What would you like?"
            placeholder={target ? "all black · no hat · under 500 · warmer" : "An outfit like Prada for 600 · Chanel · black loafers under 200"} />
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
