// The person behind the board: their sizes and budget, and a short consultation that teaches the shop their taste.
import React, { useEffect, useState } from "react";
import { GarmentPhoto } from "./nodes.jsx";
import * as api from "./api.js";
import { eur } from "./board.js";

const EMPTY = { gender: null, sizes: { clothes: "", shoes: "", waist: "" }, budget: null, body: "", city: "", learn: false, freedom: "balanced" };
const FREEDOM = [["strict", "Strict", "Does what you ask, nothing more"], ["balanced", "Balanced", "Adds an idea of its own after creative requests"],
  ["free", "Free", "Riffs after everything, takes ideas further"]];

/** Sizes, who they dress for, a usual budget, a few words about their build. Saved as it is typed. */
export function Profile({ profile, setProfile, close, openConsult, votes, notify }) {
  const [me, setMe] = useState({ ...EMPTY, ...(profile || {}), sizes: { ...EMPTY.sizes, ...(profile?.sizes || {}) } });
  const [state, setState] = useState("");
  useEffect(() => {
    if (JSON.stringify(me) === JSON.stringify({ ...EMPTY, ...(profile || {}), sizes: { ...EMPTY.sizes, ...(profile?.sizes || {}) } })) return;
    setState("Saving…");
    const t = setTimeout(() => api.saveProfile(me).then((p) => { setProfile(p); setState("Saved"); }).catch(() => setState("Not saved: the backend did not answer")), 600);
    return () => clearTimeout(t);
  }, [me]);
  const set = (k, v) => setMe((m) => ({ ...m, [k]: v }));
  const size = (k, v) => setMe((m) => ({ ...m, sizes: { ...m.sizes, [k]: v } }));
  const forget = async () => {
    if (!window.confirm("Forget every like and dislike?")) return;
    await api.forgetTaste().catch(() => null);
    notify("Your taste starts from scratch.");
  };
  return (
    <aside className="person" aria-label="About you">
      <header><h2>About you</h2><button className="icon" onClick={close} aria-label="Close">×</button></header>
      <p className="fine">The shop dresses you in your sizes and budget, and the stylist reads this before it answers. Everything is optional and stays on this machine.</p>
      <label className="row-label">Dress me in</label>
      <div className="seg" role="group" aria-label="Dress me in">
        {[[null, "Either"], ["women", "Womenswear"], ["men", "Menswear"]].map(([g, n]) => <button key={n} aria-pressed={me.gender === g} onClick={() => set("gender", g)}>{n}</button>)}
      </div>
      <div className="fields">
        <label>Clothes<input value={me.sizes.clothes} onChange={(e) => size("clothes", e.target.value)} placeholder="M or 38" /></label>
        <label>Shoes<input value={me.sizes.shoes} onChange={(e) => size("shoes", e.target.value)} placeholder="EU 41" inputMode="decimal" /></label>
        <label>Waist<input value={me.sizes.waist} onChange={(e) => size("waist", e.target.value)} placeholder="W 30" inputMode="numeric" /></label>
        <label>Usual budget<input value={me.budget ?? ""} onChange={(e) => set("budget", e.target.value.replace(/[^\d]/g, "") || null)} placeholder="800 €" inputMode="numeric" /></label>
      </div>
      <label className="row-label" htmlFor="body">Your build, in your words</label>
      <textarea id="body" rows={2} value={me.body} onChange={(e) => set("body", e.target.value)} placeholder="1.78 m, broad shoulders, I like to show my waist" />
      <label className="row-label" htmlFor="city">City</label>
      <input id="city" value={me.city} onChange={(e) => set("city", e.target.value)} placeholder="for weather and occasions" />
      <label className="row-label">The stylist's freedom</label>
      <div className="seg" role="group" aria-label="The stylist's freedom">
        {FREEDOM.map(([v, n, hint]) => <button key={v} title={hint} aria-pressed={(me.freedom || "balanced") === v} onClick={() => set("freedom", v)}>{n}</button>)}
      </div>
      <p className="fine">{FREEDOM.find(([v]) => v === (me.freedom || "balanced"))[2]}.</p>
      <label className="check"><input type="checkbox" checked={me.learn} onChange={(e) => set("learn", e.target.checked)} />
        <span>Let the stylist add what it reads on the web to its knowledge graph</span></label>
      <p className="state" aria-live="polite">{state}</p>
      <div className="taste">
        <h3>Your taste</h3>
        <p className="fine">{votes ? `${votes} likes and dislikes so far. They lean every outfit and search.` : "Like or pass on twenty pieces and the shop learns what you are drawn to."}</p>
        <button className="btn primary" onClick={openConsult}>{votes ? "Teach it more" : "Start the consultation"}</button>
        {votes > 0 && <button className="btn" onClick={forget}>Forget my taste</button>}
      </div>
    </aside>
  );
}

/** Twenty pieces as different from each other as possible: like, pass, or leave. Every answer leans the shop. */
export function Consult({ close, done, notify }) {
  const [card, setCard] = useState(null);
  const [answers, setAnswers] = useState({});
  const [round, setRound] = useState(0);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    setCard(null); setFailed(false);
    api.consult(Date.now() % 100000).then(setCard).catch(() => setFailed(true));
  }, [round]);
  const answer = (item, value) => {
    const next = answers[item.id] === value ? 0 : value;
    setAnswers((a) => ({ ...a, [item.id]: next }));
    api.shopVote(item.id, next).catch(() => notify("The vote did not reach the shop."));
  };
  const given = Object.values(answers).filter(Boolean).length;
  return (
    <div className="consult-wrap" role="dialog" aria-modal="true" aria-label="Taste consultation" onPointerDown={(e) => e.target === e.currentTarget && close()}>
      <section className="consult">
        <header>
          <div><h2>What are you drawn to?</h2>
            <p className="fine">Like what you would wear, pass on what you would not, skip the rest. {given ? `${given} answered.` : ""}</p></div>
          <button className="icon" onClick={close} aria-label="Close">×</button>
        </header>
        {failed && <p>The shop did not answer. Is FashionDealRadar's database in place?</p>}
        <div className="consult-grid">
          {!card && !failed && Array.from({ length: 12 }, (_, i) => <span className="ghost" key={i} />)}
          {card?.items.map((it) => (
            <figure key={it.id} data-answer={answers[it.id] || 0}>
              <GarmentPhoto item={it} width={360} />
              <figcaption><span>{it.brand}</span><span>{eur(it.price)}</span></figcaption>
              <div className="yn">
                <button aria-pressed={answers[it.id] === -1} onClick={() => answer(it, -1)}>Pass</button>
                <button aria-pressed={answers[it.id] === 1} onClick={() => answer(it, 1)}>Like</button>
              </div>
            </figure>
          ))}
        </div>
        <footer>
          <button className="btn" onClick={() => setRound(round + 1)}>Twenty more</button>
          <button className="btn primary" onClick={() => { done(given); close(); }}>Done</button>
        </footer>
      </section>
    </div>
  );
}
