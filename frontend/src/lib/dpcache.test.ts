import { describe, expect, it } from "vitest";
import { DpCache, dpKey } from "./dpcache";
import { histogram } from "./histogram";
import type { DpFrame, DpQuery } from "./contracts";

const q = (y: number, x: number, poses: number[] | null = null, inpaint = true): DpQuery =>
  ({ rect: { y0: y, y1: y + 1, x0: x, x1: x + 1 }, poses, inpaint });

function frame(n = 16): DpFrame {
  const image = new Float32Array(n);
  return {
    hdr: { op: "dp", rid: 1, y0: 0, y1: 1, x0: 0, x1: 1, n: 1, total: 0, max: 0, ms: 0, enc: "dense", result: null },
    image, hist: histogram(image, 16), cached: false, timing: { requested: 0, received: 0, decoded: 0 },
  };
}

describe("dpKey", () => {
  it("distinguishes rect, poses and inpaint", () => {
    const keys = [q(0, 0), q(0, 1), q(1, 0), q(0, 0, [0]), q(0, 0, [1]), q(0, 0, [0, 1]), q(0, 0, null, false),
                  { rect: { y0: 0, y1: 2, x0: 0, x1: 1 }, poses: null, inpaint: true }].map(dpKey);
    expect(new Set(keys).size).toBe(keys.length);
    expect(dpKey(q(3, 4, [1]))).toBe(dpKey(q(3, 4, [1])));
    expect(dpKey(q(0, 0, []))).not.toBe(dpKey(q(0, 0, null)));
  });
});

describe("DpCache", () => {
  it("evicts the least recently used entry", () => {
    const c = new DpCache(3);
    for (const k of ["a", "b", "c"]) c.set(k, frame());
    c.get("a");                                             // a is now the most recent
    c.set("d", frame());
    expect(c.keys()).toEqual(["c", "a", "d"]);
    expect(c.has("b")).toBe(false);
    c.set("c", frame());                                    // re-set refreshes
    c.set("e", frame());
    expect(c.keys()).toEqual(["d", "c", "e"]);
  });

  it("is bounded by bytes too, keeping at least the newest entry", () => {
    const one = frame(1000), size = one.image.byteLength + one.hist.counts.byteLength + 1024;
    const c = new DpCache(100, 2.5 * size);
    for (const k of ["a", "b", "c"]) c.set(k, frame(1000));
    expect(c.keys()).toEqual(["b", "c"]);
    expect(c.bytes).toBe(2 * size);
    const tiny = new DpCache(100, 10);
    tiny.set("big", frame(1000));
    expect(tiny.size).toBe(1);
  });

  it("delete, clear and size 0", () => {
    const c = new DpCache(4);
    c.set("a", frame()); c.set("b", frame());
    c.delete("a");
    expect(c.keys()).toEqual(["b"]);
    c.clear();
    expect([c.size, c.bytes]).toEqual([0, 0]);
    const off = new DpCache(0);
    off.set("a", frame());
    expect(off.size).toBe(0);
  });
});
