// @vitest-environment jsdom
// The wall and its panels render without the backend, and with a scripted one; the stylist's canvas actions land.
import "fake-indexeddb/auto";
import React from "react";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";
import { NO_FIT, keep } from "../board.js";
import { CardView } from "../cards.jsx";
import { Consult, Profile } from "../person.jsx";

const json = (body, ok = true) => Promise.resolve({ ok, status: ok ? 200 : 500, json: () => Promise.resolve(body) });
const sse = (events) => {
  const text = events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("");
  const bytes = new TextEncoder().encode(text);
  let done = false;
  return Promise.resolve({ ok: true, body: { getReader: () => ({ read: () => Promise.resolve(done ? { done: true } : (done = true, { done: false, value: bytes })) }) } });
};

beforeEach(() => {
  window.HTMLElement.prototype.scrollIntoView = () => {};
  window.confirm = () => true;
  Object.defineProperty(window, "innerWidth", { value: 1400, configurable: true });
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); localStorage.clear(); });

describe("without a backend", () => {
  it("opens on the wall and says the backend is offline", async () => {
    vi.spyOn(window, "fetch").mockImplementation(() => Promise.reject(new Error("offline")));
    render(<App />);
    expect(await screen.findByText(/Backend offline/)).toBeTruthy();
    expect(screen.getByText("You")).toBeTruthy();
  });
});

describe("with a scripted backend", () => {
  const items = Array.from({ length: 4 }, (_, i) => ({ id: i + 1, brand: `B${i}`, title: "piece", price: 50 + i, slot: "top", image: "", sizes: ["M"], size_ok: true }));
  let stream, saved;
  beforeEach(() => {
    saved = [];
    stream = [{ type: "start", run_id: "r1" }, { type: "step", text: "· note[#1 | oversized]" },
      { type: "action", action: { do: "note", on: "1", text: "oversized hoodie" } },
      { type: "card", card: { id: "c1", type: "trend", topic: "streetwear", score: 80, verdict: "steady", evidence_for: ["a", "b", "c"], evidence_against: [], basis: [] } },
      { type: "final", answer: "Noted it on the board.", sources: ["https://example.com/x"] }];
    vi.spyOn(window, "fetch").mockImplementation((url, opts = {}) => {
      const u = String(url);
      if (u.startsWith("/health")) return json({ status: "ok", llm: { up: false }, shop: { ready: false } });
      if (u.startsWith("/shop/status")) return json({ ready: false });
      if (u.startsWith("/profile") && opts.method === "POST") return json({ ...JSON.parse(opts.body), sizes: { clothes: "M", shoes: "", waist: "" } });
      if (u.startsWith("/profile")) return json({ gender: null, sizes: { clothes: "", shoes: "", waist: "" }, budget: null, body: "", city: "", learn: false });
      if (u.startsWith("/taste/consult")) return json({ type: "consult", items, votes: 0 });
      if (u.startsWith("/taste")) return json({ votes: 3 });
      if (u.startsWith("/route")) return json({ to: "ask" });
      if (u.startsWith("/agent/stream")) { saved.push(JSON.parse(opts.body)); return sse(stream); }
      if (u.startsWith("/boards")) return json({ id: "b", name: "x" });
      if (u.startsWith("/inspire")) return json({ pictures: [], missing: [] });
      if (u.startsWith("/bootstrap/questions")) return json([{ id: "working_name", prompt: "Name?", hint: "" }]);
      return json({});
    });
  });

  it("warns that Ollama is not running", async () => {
    render(<App />);
    expect(await screen.findByText(/Ollama is not running/)).toBeTruthy();
  });

  it("sends the canvas and the conversation, and carries out the stylist's actions", async () => {
    const { container } = render(<App />);
    await act(async () => { await new Promise((r) => setTimeout(r, 50)); });
    fireEvent.click(screen.getByText("Board"));                       // a moodboard to act on: #1
    const input = container.querySelector(".ask .field input");
    fireEvent.change(input, { target: { value: "what is trending in streetwear?" } });
    fireEvent.submit(input.closest("form"));
    await waitFor(() => expect(saved.length).toBe(1));
    expect(saved[0].board[0]).toMatchObject({ ref: "1", kind: "moodboard" });
    expect(saved[0].run_id).toMatch(/^run-/);
    await waitFor(() => expect(container.querySelector(".text-node, [class*='text-node']")).toBeTruthy());
    await waitFor(() => expect(screen.getAllByText(/oversized hoodie/).length).toBeGreaterThan(0));
    expect(await screen.findByText(/An estimate: no data behind this score/)).toBeTruthy();
    expect(await screen.findByText("example.com")).toBeTruthy();         // sources as a footer, not as cards
    expect(container.querySelectorAll(".source-card").length).toBe(0);
    // the next question carries the conversation, including what was done on the board
    fireEvent.change(input, { target: { value: "and cheaper?" } });
    fireEvent.submit(input.closest("form"));
    await waitFor(() => expect(saved.length).toBe(2));
    const hist = saved[1].history;
    expect(hist.map((h) => h.role)).toEqual(["user", "ai"]);
    expect(hist[1].text).toContain("On the board");
  });

  it("opens the brand interview from words", async () => {
    const { container } = render(<App />);
    const input = container.querySelector(".ask .field input");
    fireEvent.change(input, { target: { value: "I want to create my own brand" } });
    fireEvent.submit(input.closest("form"));
    expect(await screen.findByText("Brand interview")).toBeTruthy();
    expect(screen.getAllByText("Create the brand").length).toBeGreaterThan(0);
  });
});

describe("panels and cards", () => {
  it("profile saves what is typed", async () => {
    const save = vi.spyOn(window, "fetch").mockImplementation((u, o) => json(JSON.parse(o?.body || "{}")));
    const setProfile = vi.fn();
    render(<Profile profile={null} setProfile={setProfile} close={() => {}} openConsult={() => {}} votes={0} notify={() => {}} />);
    fireEvent.change(screen.getByPlaceholderText("M or 38"), { target: { value: "M" } });
    await waitFor(() => expect(save).toHaveBeenCalled(), { timeout: 2000 });
    expect(JSON.parse(save.mock.calls.at(-1)[1].body).sizes.clothes).toBe("M");
  });

  it("the consultation votes", async () => {
    const calls = [];
    vi.spyOn(window, "fetch").mockImplementation((u, o) => { calls.push([String(u), o?.body]); return String(u).startsWith("/taste/consult") ? json({ items: [{ id: 9, brand: "X", title: "t", price: 10, image: "" }] }) : json({ ok: true }); });
    render(<Consult close={() => {}} done={() => {}} notify={() => {}} />);
    fireEvent.click(await screen.findByText("Like"));
    await waitFor(() => expect(calls.some(([u, b]) => u === "/shop/vote" && JSON.parse(b).value === 1)).toBe(true));
  });

  it("a trend card shows its runway curve and what it rests on", () => {
    render(<CardView card={{ type: "trend", topic: "streetwear", score: 82, verdict: "up", evidence_for: [], evidence_against: [],
      basis: ["runway 1991–2024", "3 web sources"], runway: { span: "1991–2024", concept: "streetwear", direction: "rising", values: [0, .1, .3], lately: ["Prada"] } }} />);
    expect(screen.getByText(/Based on runway 1991–2024 and 3 web sources/)).toBeTruthy();
    expect(screen.getByText(/On the runway, 1991–2024/)).toBeTruthy();
  });
});

describe("the director's skills on the wall", () => {
  it("rates the outfit, and a change from the critique swaps a piece", async () => {
    const shopCalls = [];
    const coat = { id: 70, brand: "Julius", title: "coat", price: 400, slot: "outer", image: "https://x/c.jpg" };
    const boots = { id: 71, brand: "Ann", title: "boots", price: 120, slot: "shoes", image: "https://x/b.jpg" };
    let streamBody = null;
    vi.spyOn(window, "fetch").mockImplementation((url, opts = {}) => {
      const u = String(url);
      if (u.startsWith("/route")) return json({ to: "critique" });
      if (u.startsWith("/shop/ask")) { shopCalls.push(JSON.parse(opts.body).text); return json({ type: "shop", items: [boots] }); }
      if (u.startsWith("/shop/outfit")) return json({ type: "outfit", title: "Look", slots: [{ slot: "outer", label: "Outerwear", options: [coat] }], total: 400, gender: "men" });
      if (u.startsWith("/agent/stream")) {
        streamBody = JSON.parse(opts.body);
        return sse([{ type: "start", run_id: "r" }, { type: "visit", target: "1", text: "Looking at the outfit" },
          { type: "card", card: { type: "critique", target: "1", score: 7, verdict: "Strong coat, weak shoes.", works: ["the coat"],
            improve: [{ slot: "shoes", change: "black leather boots", why: "weight", action: { do: "swap", on: "1", slot: "shoes", query: "black leather boots" } }] } },
          { type: "final", answer: "7/10. Strong coat, weak shoes.", sources: [] }]);
      }
      if (u.startsWith("/inspire")) return json({ pictures: [], missing: [] });
      return json({});
    });
    await keep("fg_canvas_v5", { id: "b1", name: "", edges: [], nodes: [{ id: "o1", kind: "outfit", x: 0, y: 0, w: 780, fit: { ...NO_FIT },
      card: { type: "outfit", title: "Look", slots: [{ slot: "outer", label: "Outerwear", options: [coat] }], total: 400, gender: "men" } }] });
    const { container } = render(<App />);
    expect(await screen.findByText("Julius")).toBeTruthy();
    const input = container.querySelector(".ask .field input");
    fireEvent.change(input, { target: { value: "rate my outfit" } });
    fireEvent.submit(input.closest("form"));
    await waitFor(() => expect(streamBody).toBeTruthy());
    expect(streamBody.skill).toBe("critique");
    expect(streamBody.board[0]).toMatchObject({ ref: "1", kind: "outfit", total: 400, images: ["https://x/c.jpg"] });
    expect(await screen.findByText("Strong coat, weak shoes.")).toBeTruthy();
    expect(container.querySelector(".stylist-cursor")).toBeTruthy();
    fireEvent.click(screen.getByText("Swap it"));
    await waitFor(() => expect(shopCalls).toEqual(["black leather boots men"]));
    expect(await screen.findByText("Ann")).toBeTruthy();                 // the boots are in the outfit now
  });
});

describe("styling a moodboard by hand", () => {
  it("lays it out: paper, edges, a crop, colour chips and a title", async () => {
    const look = (id, x) => ({ id, kind: "look", parent: "f1", look: 1, title: "Yohji Yamamoto — Fall 2019", image: "/shop/runway/1.jpg", w: 200, x, y: 80, colours: ["#111111", "#2a2a2a"] });
    await keep("fg_canvas_v5", { id: "b2", name: "", edges: [], nodes: [{ id: "f1", kind: "frame", name: "", x: 0, y: 0, w: 900, h: 640 },
      look("l1", 20), look("l2", 240), { ...look("l3", 460), colours: ["#d8d2c4"] }] });
    vi.spyOn(window, "fetch").mockImplementation((url, opts = {}) => {
      const u = String(url);
      if (u.startsWith("/route")) return json({ to: "compose_board" });
      if (u.startsWith("/agent/stream")) return sse([{ type: "visit", target: "1", text: "Laying the board out" },
        { type: "action", action: { do: "compose", on: "1", title: "Black Silence", paper: "" } }, { type: "final", answer: "Laid it out.", sources: [] }]);
      if (u.startsWith("/cutout")) return Promise.resolve({ ok: false, status: 422 });
      return json({ pictures: [], missing: [] });
    });
    const { container } = render(<App />);
    await act(async () => { await new Promise((r) => setTimeout(r, 30)); });
    const input = container.querySelector(".ask .field input");
    fireEvent.change(input, { target: { value: "make my moodboard beautiful" } });
    fireEvent.submit(input.closest("form"));
    expect(await screen.findByText("Black Silence", {}, { timeout: 6000 })).toBeTruthy();
    await waitFor(() => expect(container.querySelectorAll(".colour-node").length).toBeGreaterThanOrEqual(3), { timeout: 3000 });
    expect(container.querySelector(".frame").style.backgroundColor).not.toBe("rgb(255, 255, 255)");   // dark pictures: bone paper
    expect(await screen.findByText(/Laid it out/)).toBeTruthy();
  }, 15000);
});

describe("a new moodboard from a brief", () => {
  it("builds it from what the stylist gathered and lays it out", async () => {
    let body = null;
    const look = (i) => ({ kind: "look", look: i, title: `Alexander McQueen — Fall ${1996 + i} Ready-to-Wear`, image: `/shop/runway/${i}.jpg`, colours: ["#151515"] });
    vi.spyOn(window, "fetch").mockImplementation((url, opts = {}) => {
      const u = String(url);
      if (u.startsWith("/route")) return json({ to: "make_board" });
      if (u.startsWith("/agent/stream")) {
        body = JSON.parse(opts.body);
        return sse([{ type: "step", text: "Going through the runway archive" },
          { type: "action", action: { do: "board", title: "Savage Beauty", paper: "bone", words: ["bone and lace"], palette: ["#7a1f2b"],
            pictures: [look(1), look(5), { kind: "image", src: "/image?url=moor", title: "moor", fit: .3, colours: ["#556655"] }] } },
          { type: "final", answer: "“Savage Beauty”: 2 runway looks.", sources: [] }]);
      }
      if (u.startsWith("/cutout")) return Promise.resolve({ ok: false, status: 422 });
      return json({ pictures: [], missing: [] });
    });
    const { container } = render(<App />);
    await act(async () => { await new Promise((r) => setTimeout(r, 30)); });
    const input = container.querySelector(".ask .field input");
    fireEvent.change(input, { target: { value: "create a moodboard inspired by archival McQueen" } });
    fireEvent.submit(input.closest("form"));
    await waitFor(() => expect(body?.skill).toBe("make_board"));
    expect(await screen.findByText("Savage Beauty", {}, { timeout: 6000 })).toBeTruthy();
    expect(screen.getByText("bone and lace")).toBeTruthy();
    expect([...container.querySelectorAll(".frame-name")].length).toBeGreaterThan(0);
    expect(await screen.findByText(/2 runway looks/)).toBeTruthy();
  }, 15000);
});
