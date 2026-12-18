import { describe, expect, it } from "vitest";
import { binEdge, binWidthAt, histogram, histogramSparse, percentile } from "./histogram";
import type { Histogram } from "./contracts";

// ------------------------------------------------------------------ realistic test data (seeded)

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {                                          // mulberry32
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function poisson(r: () => number, lam: number): number {
  if (lam <= 0) return 0;
  if (lam > 30) {                                         // normal approximation
    const g = Math.sqrt(-2 * Math.log(r() + 1e-300)) * Math.cos(2 * Math.PI * r());
    return Math.max(0, Math.round(lam + Math.sqrt(lam) * g));
  }
  const L = Math.exp(-lam);
  let k = 0, p = 1;
  do { k++; p *= r(); } while (p > L);
  return k - 1;
}

/** Sparse 512x512 DP: weak diffuse background, a bright central disk with a saturated core, Bragg disks. */
function sparseDp(seed: number, frames = 1, sig = 512): Float32Array {
  const r = rng(seed), img = new Float32Array(sig * sig), c = sig / 2;
  const spots = [[-80, 0], [80, 0], [0, -80], [0, 80], [-80, -80], [80, 80]];
  for (let y = 0; y < sig; y++) for (let x = 0; x < sig; x++) {
    const d = Math.hypot(y - c, x - c);
    let lam = 0.003 / (1 + d / 100);
    if (d < 18) lam = 40 * (1 + 3 * Math.exp(-d * d / 8));
    if (d < 1.5) lam = 2e4;
    for (const [dy, dx] of spots) if (Math.hypot(y - c - dy, x - c - dx) < 6) lam += 2;
    img[y * sig + x] = poisson(r, lam * frames);
  }
  img[c * sig + c] = 1e5;                                 // counts from 1 to 1e5
  return img;
}

/** Inpainted DP: a few masked pixels hold dyadic means of their neighbours (fractional values). */
function inpaintedDp(seed: number): Float32Array {
  const img = sparseDp(seed), r = rng(seed + 1);
  for (let i = 0; i < 300; i++) img[(r() * img.length) | 0] = Math.round(r() * 20) / 4;
  return img;
}

/** Strain map (%): normal values, NaN at failed fits, a few outliers, exact zeros. */
function strainMap(seed: number, n = 200 * 200): Float32Array {
  const r = rng(seed), a = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const u = r();
    if (u < 0.05) a[i] = NaN;
    else if (u < 0.06) a[i] = 0;
    else if (u < 0.062) a[i] = (r() - 0.5) * 20;
    else a[i] = 0.3 * Math.sqrt(-2 * Math.log(r() + 1e-300)) * Math.cos(2 * Math.PI * r());
  }
  a[7] = Infinity;
  return a;
}

/** Exact percentile by sorting (numpy's default linear interpolation) and the matching error bound. */
function exact(data: Float32Array, p: number, nonzero: boolean, h: Histogram): { v: number; tol: number } {
  const vals = Array.from(data).filter((v) => Number.isFinite(v) && (!nonzero || v !== 0)).sort((a, b) => a - b);
  const N = vals.length;
  if (!N) return { v: 0, tol: 0 };
  const r = (p / 100) * (N - 1), k = Math.floor(r), f = r - k;
  const a = vals[k], b = k + 1 < N ? vals[k + 1] : a;
  const tol = Math.max(binWidthAt(h, a), binWidthAt(h, b)) * 1.01 + 1e-12 * Math.max(Math.abs(a), Math.abs(b));
  return { v: a + f * (b - a), tol };
}

const PS = [0, 0.1, 0.5, 1, 5, 25, 50, 75, 90, 95, 99, 99.5, 99.9, 99.99, 100];

function checkAll(data: Float32Array, name: string) {
  const h = histogram(data);
  for (const nonzero of [false, true]) {
    for (const p of PS) {
      const est = percentile(h, p, nonzero), { v, tol } = exact(data, p, nonzero, h);
      if (!(Math.abs(est - v) <= tol)) {
        throw new Error(`${name}: p=${p} nonzero=${nonzero}: histogram ${est}, exact ${v}, tol ${tol}`);
      }
    }
  }
  return h;
}

// ------------------------------------------------------------------ tests

describe("histogram", () => {
  it("bins a sparse DP logarithmically with zeros counted apart", () => {
    const dp = sparseDp(1), h = histogram(dp);
    const nz = dp.filter((v) => v !== 0).length;
    expect(h.bins).toBe(4096);
    expect(h.log).toBe(true);
    expect(h.lo).toBe(1);
    expect(h.hi).toBe(1e5);
    expect(h.n).toBe(dp.length);
    expect(h.zeros).toBe(dp.length - nz);
    expect(h.zeros / h.n).toBeGreaterThan(0.9);          // mostly zeros
    expect(h.nan).toBe(0);
    expect(h.counts.reduce((s, c) => s + c, 0)).toBe(nz);
  });

  it("bins data with negatives linearly, zeros inside counts, NaN and inf apart", () => {
    const m = strainMap(2), h = histogram(m);
    const finite = m.filter(Number.isFinite);
    expect(h.log).toBe(false);
    expect(h.lo).toBe(Math.min(...finite));
    expect(h.hi).toBe(Math.max(...finite));
    expect(h.nan).toBe(m.length - finite.length);
    expect(h.n).toBe(finite.length);
    expect(h.zeros).toBe(finite.filter((v) => v === 0).length);
    expect(h.counts.reduce((s, c) => s + c, 0)).toBe(finite.length);
  });

  it("takes a bin count", () => {
    const h = histogram(sparseDp(3, 1, 64), 256);
    expect(h.bins).toBe(256);
    expect(h.counts.length).toBe(256);
  });

  it("histogramSparse equals the histogram of the dense image", () => {
    const dp = sparseDp(4, 1, 128);
    const vals = dp.filter((v) => v !== 0);
    const a = histogram(dp), b = histogramSparse(vals, dp.length - vals.length);
    expect(b).toEqual(a);
    const m = strainMap(5, 5000), mv = m.filter((v) => v !== 0);
    expect(histogramSparse(mv, m.length - mv.length)).toEqual(histogram(m));
  });

  it("log bins are exact: value v is in bin b iff edge(b) <= v < edge(b + 1), for any range", () => {
    const r = rng(7);
    const cases = [
      Float32Array.from({ length: 20000 }, () => Math.floor(1 + 1e5 * r() ** 6)),                 // counts
      Float32Array.from({ length: 20000 }, () => 1e4 * (1 + 1e-4 * r())),                          // narrow
      Float32Array.from({ length: 20000 }, () => (r() < 0.5 ? 1e-42 * (1 + 100 * r()) : 1e-30 * r())),   // subnormal
      Float32Array.from({ length: 20000 }, () => 1e-30 * 10 ** (60 * r())),                        // huge range
    ];
    for (const data of cases) {
      const h = histogram(data, 512), ref = new Uint32Array(512);
      for (const v of data) {
        if (!(v > 0)) continue;
        let b = 0;
        while (b < 511 && v >= binEdge(h, b + 1)) b++;
        ref[b]++;
      }
      expect(Array.from(h.counts)).toEqual(Array.from(ref));
    }
  });

  it("handles degenerate images", () => {
    expect(histogram(new Float32Array(0))).toMatchObject({ n: 0, nan: 0, zeros: 0, lo: 0, hi: 0 });
    expect(histogram(new Float32Array(10))).toMatchObject({ n: 10, zeros: 10, log: true, lo: 0, hi: 0 });
    expect(histogram(new Float32Array(10).fill(NaN))).toMatchObject({ n: 0, nan: 10 });
    expect(histogram(new Float32Array(10).fill(7))).toMatchObject({ n: 10, zeros: 0, log: true, lo: 7, hi: 7 });
    expect(histogram(new Float32Array([-2]))).toMatchObject({ n: 1, log: false, lo: -2, hi: -2 });
  });
});

describe("percentile", () => {
  it("matches exact sorting on sparse Poisson DPs (error <= one bin width)", () => {
    for (const seed of [11, 12]) checkAll(sparseDp(seed), `sparse DP ${seed}`);
  });

  it("matches exact sorting on summed and inpainted DPs", () => {
    checkAll(sparseDp(13, 200), "summed DP");
    checkAll(inpaintedDp(14), "inpainted DP");
  });

  it("matches exact sorting on strain maps with NaN, inf, zeros and negatives", () => {
    for (const seed of [21, 22]) checkAll(strainMap(seed), `strain ${seed}`);
    const shifted = strainMap(23).map((v) => v - 5);    // all negative
    checkAll(shifted, "negative map");
  });

  it("matches exact sorting on a positive layer (virtual image)", () => {
    const r = rng(31), a = new Float32Array(300 * 300);
    for (let i = 0; i < a.length; i++) a[i] = 1e4 + 3e3 * r() + (r() < 0.01 ? 1e5 : 0);
    checkAll(a, "virtual image");
  });

  it("reproduces the DP contrast rules: min % over all pixels, max % over non-zero pixels", () => {
    const dp = sparseDp(41), h = histogram(dp);
    // >90 % zeros: a low min % is 0, while max % only looks at the counts
    expect(percentile(h, 50)).toBe(0);
    expect(percentile(h, 0)).toBe(0);
    expect(percentile(h, 100)).toBe(1e5);
    expect(percentile(h, 100, true)).toBe(1e5);
    expect(percentile(h, 0, true)).toBe(1);
    expect(percentile(h, 50, true)).toBeGreaterThanOrEqual(1);
  });

  it("is exact at the extremes and clamps p", () => {
    const m = strainMap(51), h = histogram(m), f = m.filter(Number.isFinite);
    expect(percentile(h, 0)).toBe(Math.min(...f));
    expect(percentile(h, 100)).toBe(Math.max(...f));
    expect(percentile(h, -5)).toBe(percentile(h, 0));
    expect(percentile(h, 105)).toBe(percentile(h, 100));
  });

  it("handles constant, all-zero, all-NaN and single-value images", () => {
    for (const p of [0, 0.5, 50, 99.5, 100]) {
      for (const nz of [false, true]) {
        expect(percentile(histogram(new Float32Array(100).fill(3.25)), p, nz)).toBe(3.25);
        expect(percentile(histogram(new Float32Array(100).fill(-1.5)), p, nz)).toBe(-1.5);
        expect(percentile(histogram(new Float32Array(100)), p, nz)).toBe(0);
        expect(percentile(histogram(new Float32Array(100).fill(NaN)), p, nz)).toBe(0);
        expect(percentile(histogram(new Float32Array([42])), p, nz)).toBe(42);
        expect(percentile(histogram(new Float32Array(0)), p, nz)).toBe(0);
      }
    }
    // a single count among zeros: min % sees zeros, max % sees the count
    const one = new Float32Array(1000);
    one[5] = 17;
    const h = histogram(one);
    expect(percentile(h, 99)).toBe(0);
    expect(percentile(h, 100)).toBe(17);
    expect(percentile(h, 0, true)).toBe(17);
    expect(percentile(h, 99.5, true)).toBe(17);
  });

  it("is monotonic in p", () => {
    const h = histogram(sparseDp(61, 3));
    for (const nz of [false, true]) {
      let prev = -Infinity;
      for (let p = 0; p <= 100; p += 0.25) {
        const v = percentile(h, p, nz);
        expect(v).toBeGreaterThanOrEqual(prev);
        prev = v;
      }
    }
  });
});
