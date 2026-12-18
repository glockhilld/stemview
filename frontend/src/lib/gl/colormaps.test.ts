import { describe, expect, it } from "vitest";
import { CMAPS, NAN_RGB, lut, lutIndex, lutRGBA, scaleRange, scaleValue, unscaleValue } from "./colormaps";

// FNV-1a of each LUT as produced by the M2 client's colormaps.js (src/stemview/static/), recorded when this
// module was ported, so that the check survives the removal of the M2 client.
const GOLDEN: Record<string, string> = {
  gray: "7f16e8c5", viridis: "07276e94", inferno: "edc9c480", magma: "d3912ded", RdBu_r: "425b83b3", PiYG: "6519ab90",
};

function fnv(a: ArrayLike<number>): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < a.length; i++) { h ^= a[i]; h = Math.imul(h, 0x01000193) >>> 0; }
  return h.toString(16).padStart(8, "0");
}

type M2 = { lut(name: string): Uint8ClampedArray; CMAPS: string[] };
const legacy = Object.values(import.meta.glob<M2>("../../../../src/stemview/static/colormaps.js", { eager: true }))[0];

describe("colormaps", () => {
  it("has the server's maps in its order", () => {
    expect([...CMAPS]).toEqual(["gray", "viridis", "inferno", "magma", "RdBu_r", "PiYG"]);
  });

  it.each(Object.keys(GOLDEN))("%s matches the recorded M2 table", (name) => {
    const L = lut(name);
    expect(L).toBeInstanceOf(Uint8Array);
    expect(L.length).toBe(256 * 3);
    expect(fnv(L)).toBe(GOLDEN[name]);
  });

  // skipped once the M2 client is removed: the golden hashes above cover it
  it.skipIf(!legacy)("is identical to the M2 colormaps.js for every map", () => {
    expect([...CMAPS]).toEqual(legacy.CMAPS);
    for (const name of CMAPS) expect(Array.from(lut(name))).toEqual(Array.from(legacy.lut(name)));
  });

  it("falls back to gray and caches", () => {
    expect(Array.from(lut("nope"))).toEqual(Array.from(lut("gray")));
    expect(lut("viridis")).toBe(lut("viridis"));
  });

  it("RGBA table repeats RGB with opaque alpha", () => {
    for (const name of CMAPS) {
      const L = lut(name), A = lutRGBA(name);
      expect(A.length).toBe(1024);
      for (let i = 0; i < 256; i++) {
        expect([A[4 * i], A[4 * i + 1], A[4 * i + 2], A[4 * i + 3]]).toEqual([L[3 * i], L[3 * i + 1], L[3 * i + 2], 255]);
      }
    }
  });

  it("NaN colour is the M2 one", () => expect([...NAN_RGB]).toEqual([40, 40, 48]));
});

describe("scales", () => {
  it("linear / log1p / sqrt with negatives clamped to 0", () => {
    expect(scaleValue(-3, "linear")).toBe(-3);
    expect(scaleValue(9, "sqrt")).toBe(3);
    expect(scaleValue(-9, "sqrt")).toBe(0);
    expect(scaleValue(Math.E - 1, "log")).toBeCloseTo(1, 15);
    expect(scaleValue(-5, "log")).toBe(0);
    expect(Number.isNaN(scaleValue(NaN, "log"))).toBe(true);
  });

  it("unscale inverts scale for non-negative values", () => {
    for (const s of ["linear", "log", "sqrt"] as const) {
      for (const v of [0, 0.5, 1, 7, 1234.5, 1e6]) expect(unscaleValue(scaleValue(v, s), s)).toBeCloseTo(v, 6);
    }
  });

  it("lutIndex reproduces the M2 colouring rule", () => {
    // M2 view.js: a = tf(vmin), b = tf(vmax), q = ((tf(v) - a) * 255 / ((b - a) || 1)) | 0, clamped to [0, 255]
    const m2 = (v: number, lo: number, hi: number, s: "linear" | "log" | "sqrt") => {
      const a = scaleValue(lo, s), b = scaleValue(hi, s), inv = 255 / ((b - a) || 1);
      const q = ((scaleValue(v, s) - a) * inv) | 0;
      return q < 0 ? 0 : q > 255 ? 255 : q;
    };
    let seed = 12345;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
    for (const s of ["linear", "log", "sqrt"] as const) {
      for (let k = 0; k < 2000; k++) {
        const lo = (rnd() - 0.5) * 100, hi = lo + rnd() * 1000, v = (rnd() - 0.3) * 1500;
        expect(lutIndex(v, lo, hi, s)).toBe(m2(v, lo, hi, s));
      }
    }
    expect(lutIndex(5, 0, 10, "linear")).toBe(127);
    expect(lutIndex(10, 0, 10, "linear")).toBe(255);
    expect(lutIndex(-1, 0, 10, "linear")).toBe(0);
    expect(lutIndex(3, 3, 3, "linear")).toBe(0);              // vmin == vmax: factor 255
    expect(lutIndex(4, 3, 3, "linear")).toBe(255);
    expect(lutIndex(NaN, 0, 1, "linear")).toBe(-1);
    expect(lutIndex(Infinity, 0, 1, "linear")).toBe(255);       // M2 wrapped +Inf to 0 (|0); clamped here
  });

  it("scaleRange guards non-finite limits", () => {
    expect(scaleRange(0, 10, "linear")).toEqual({ a: 0, inv: 25.5 });
    expect(scaleRange(NaN, NaN, "linear")).toEqual({ a: 0, inv: 255 });
    expect(scaleRange(0, 99, "sqrt").inv).toBeCloseTo(255 / Math.sqrt(99), 12);
  });
});
