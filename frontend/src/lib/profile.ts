// Curves from images: radial and line profiles, histograms as curves; plain functions, distances in px.
import type { Histogram, ImageData2D } from "./contracts";
import { binEdge } from "./histogram";

/** A line on an image, in image coordinates (pixel (i, j) covers [j, j + 1] x [i, i + 1]). */
export interface Line { y0: number; x0: number; y1: number; x1: number }
export interface Curve { x: Float64Array; y: Float64Array }

export const lineLength = (l: Line) => Math.hypot(l.y1 - l.y0, l.x1 - l.x0);
/** Degrees from x (right) towards y (down), in (-180, 180]. */
export const lineAngle = (l: Line) => (Math.atan2(l.y1 - l.y0, l.x1 - l.x0) * 180) / Math.PI || 0;

/** Mean value at distance 0, 1, 2, ... px from `centre` (cy, cx: pixel centres at integers); pixels with a mask code and
 *  NaN are left out, a distance without pixels is NaN. */
export function radialProfile(img: ImageData2D, centre: [number, number], mask: Uint8Array | null = null): Curve {
  const { width: w, height: h, data } = img, [cy, cx] = centre;
  const n = Math.ceil(Math.max(Math.hypot(cy, cx), Math.hypot(h - 1 - cy, cx), Math.hypot(cy, w - 1 - cx), Math.hypot(h - 1 - cy, w - 1 - cx))) + 1;
  const sum = new Float64Array(n), num = new Float64Array(n);
  for (let y = 0, i = 0; y < h; y++) {
    const dy2 = (y - cy) ** 2;
    for (let x = 0; x < w; x++, i++) {
      const v = data[i];
      if (v !== v || (mask && mask[i])) continue;
      const r = Math.round(Math.sqrt(dy2 + (x - cx) ** 2));
      sum[r] += v; num[r]++;
    }
  }
  return { x: Float64Array.from({ length: n }, (_, i) => i), y: sum.map((s, i) => (num[i] ? s / num[i] : NaN)) };
}

/** Values along a line, about one per px, averaged over `width` px across it (linear interpolation between pixels). */
export function lineProfile(img: ImageData2D, l: Line, width = 1): Curve {
  const { width: w, height: h, data } = img, L = lineLength(l), n = Math.max(2, Math.round(L) + 1);
  const x = new Float64Array(n), y = new Float64Array(n), k = Math.max(1, Math.round(width));
  const uy = L ? (l.y1 - l.y0) / L : 0, ux = L ? (l.x1 - l.x0) / L : 0;
  const at = (py: number, px: number) => {                       // pixel centres at integers
    if (py < -0.5 || px < -0.5 || py > h - 0.5 || px > w - 0.5) return NaN;
    const a = Math.min(h - 1, Math.max(0, py)), b = Math.min(w - 1, Math.max(0, px));
    const i = Math.min(h - 1, Math.floor(a)), j = Math.min(w - 1, Math.floor(b)), i1 = Math.min(h - 1, i + 1), j1 = Math.min(w - 1, j + 1);
    const fy = a - i, fx = b - j, mix = (p: number, q: number, f: number) => (f === 0 ? p : p * (1 - f) + q * f);
    return mix(mix(data[i * w + j], data[i * w + j1], fx), mix(data[i1 * w + j], data[i1 * w + j1], fx), fy);
  };
  for (let s = 0; s < n; s++) {
    const t = (x[s] = (L * s) / (n - 1));
    let sum = 0, num = 0;
    for (let c = 0; c < k; c++) {
      const off = c - (k - 1) / 2, v = at(l.y0 - 0.5 + t * uy + off * ux, l.x0 - 0.5 + t * ux - off * uy);
      if (v === v) { sum += v; num++; }
    }
    y[s] = num ? sum / num : NaN;
  }
  return { x, y };
}

/** Number of values over the value, in at most `most` steps; for log-spaced bins x is log10 of the value. */
export function histogramCurve(h: Histogram, most = 128): Curve {
  const step = Math.max(1, Math.ceil(h.bins / most)), n = Math.ceil(h.bins / step), x = new Float64Array(n), y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const a = binEdge(h, i * step), b = binEdge(h, Math.min(h.bins, (i + 1) * step));
    x[i] = h.log ? Math.log10(Math.sqrt(a * b)) : (a + b) / 2;
    if (i === 0) x[i] = h.log ? Math.log10(a) : a;               // the ends of the curve are those of the values
    if (i === n - 1) x[i] = h.log ? Math.log10(b) : b;
    for (let k = i * step; k < Math.min(h.bins, (i + 1) * step); k++) y[i] += h.counts[k];
  }
  return { x, y };
}

/** The smallest 1, 2 or 5 x 10^n that is >= v. */
export function niceLength(v: number): number {
  const e = 10 ** Math.floor(Math.log10(v));
  return [1, 2, 5, 10].map((m) => m * e).find((m) => m >= v * (1 - 1e-9))!;
}

/** Positions (row by row) whose value is within [lo, hi], their number and their bounding box (null: none). */
export function within(img: ImageData2D, lo: number, hi: number) {
  const { width: w, height: h, data } = img, on = new Uint8Array(w * h);
  lo = Math.fround(lo); hi = Math.fround(hi);                   // the map is float32: so are its limits, as on the server
  let n = 0, y0 = h, y1 = 0, x0 = w, x1 = 0;
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) {
    if (!(data[i] >= lo && data[i] <= hi)) continue;
    on[i] = 1; n++;
    y0 = Math.min(y0, y); y1 = y + 1; x0 = Math.min(x0, x); x1 = Math.max(x1, x + 1);
  }
  return { on, n, rect: n ? { y0, y1, x0, x1 } : null };
}

/** The part `r` of a 0 / 1 image as base64 of packed bits, row by row, first position in the highest bit. */
export function packBits(on: Uint8Array, width: number, r: { y0: number; y1: number; x0: number; x1: number }): string {
  const out = new Uint8Array(Math.ceil(((r.y1 - r.y0) * (r.x1 - r.x0)) / 8));
  let k = 0;
  for (let y = r.y0; y < r.y1; y++) for (let x = r.x0; x < r.x1; x++, k++) if (on[y * width + x]) out[k >> 3] |= 128 >> (k & 7);
  let s = "";
  for (let i = 0; i < out.length; i += 8192) s += String.fromCharCode(...out.subarray(i, i + 8192));
  return btoa(s);
}
