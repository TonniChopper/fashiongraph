// @vitest-environment jsdom
// Pure helpers of the board: what feeds an outfit, and what a card says to it.
import { describe, expect, it } from "vitest";
import { cardWords, clean, feeding, sourcesOf } from "../board.js";

describe("cardWords", () => {
  it("lets a trend or a styling card steer an outfit by its topic", () => {
    expect(cardWords({ type: "trend", topic: "streetwear", verdict: "long text" })).toBe("streetwear");
    expect(cardWords({ type: "style", title: "Gallery opening" })).toBe("Gallery opening");
    expect(cardWords({ type: "answer", text: "anything" })).toBe("");
  });
});

describe("feeding and sourcesOf", () => {
  const nodes = [
    { id: "f", kind: "frame" },
    { id: "l", kind: "look", parent: "f", look: 7 },
    { id: "c", kind: "colour", parent: "f", hex: "#7a2a22" },
    { id: "t", kind: "card", card: { type: "trend", topic: "streetwear" } },
    { id: "n", kind: "text", text: "  oversized  " },
    { id: "o", kind: "outfit" },
  ];
  const edges = [{ a: "f", b: "o" }, { a: "t", b: "o" }, { a: "n", b: "t" }];

  it("follows threads back and takes a moodboard for what is on it", () => {
    expect(feeding(nodes, edges, "o").map((n) => n.id).sort()).toEqual(["c", "f", "l", "n", "t"]);
  });

  it("turns them into one recipe whose key changes with it", () => {
    const src = sourcesOf(feeding(nodes, edges, "o"));
    expect(src.recipe.looks).toEqual([7]);
    expect(src.recipe.palette).toEqual(["#7a2a22"]);
    expect(src.recipe.words).toContain("oversized");
    expect(src.recipe.words).toContain("streetwear");
    const again = sourcesOf(feeding(nodes, edges.slice(0, 1), "o"));
    expect(again.key).not.toEqual(src.key);
  });
});

describe("clean", () => {
  it("keeps only what is set", () => {
    expect(clean({ a: 1, b: null, c: "", d: [], e: {}, f: [1], g: { x: 1 } })).toEqual({ a: 1, f: [1], g: { x: 1 } });
  });
});

describe("editorial", () => {
  const frame = { x: 0, y: 0, w: 1280, h: 940 };
  const pics = (n) => Array.from({ length: n }, (_, i) => ({ id: `p${i}`, kind: "look", w: 200, ratio: 1.5 }));
  it("places every picture inside the board, the first one largest, for small and full boards", async () => {
    const { editorial } = await import("../board.js");
    for (const n of [3, 8, 12, 18]) {
      const at = editorial(frame, pics(n), () => 0.37);
      expect(Object.keys(at).length).toBe(n);
      const ws = Object.values(at).map((p) => p.w);
      expect(ws[0]).toBe(Math.max(...ws));
      for (const p of Object.values(at)) {
        expect(p.x + p.w / 2).toBeGreaterThan(0);
        expect(p.x + p.w / 2).toBeLessThan(frame.w);
        expect(p.y).toBeGreaterThanOrEqual(0);
      }
    }
  });
});
