// Histograms of float images and percentiles from them (contrast without sampling and sorting).
//
// Counts data (no negative values) gets log-spaced bins over the finite non-zero values, with exact zeros
// counted separately: a sparse DP is mostly zeros plus counts from 1 to 1e5, and log bins keep the relative
// resolution constant over that range. Data with negative values (strain maps) gets linear bins over
// [min, max]; exact zeros are then inside `counts` and also counted in `zeros`. NaN and +-inf are counted in
// `nan` and nowhere else.
//
// percentile() interpolates linearly between order statistics (numpy's default, the server's X-Range rule) and
// estimates each order statistic inside its bin, so its error is at most the width of the bin(s) involved.

import type { Histogram, HistogramModule } from "./contracts";

export const DEFAULT_BINS = 4096;

/** Histogram of a dense image. */
export function histogram(data: Float32Array, bins: number = DEFAULT_BINS): Histogram {
  return histogramOf(data, 0, bins);
}

/** Histogram of a sparse image: `values` (the stored entries) plus `zeros` implicit zeros. */
export function histogramSparse(values: Float32Array, zeros: number, bins: number = DEFAULT_BINS): Histogram {
  return histogramOf(values, zeros, bins);
}

function histogramOf(values: Float32Array, extraZeros: number, bins: number): Histogram {
  bins = Math.max(1, Math.floor(bins));
  const len = values.length;
  let min = Infinity, max = -Infinity, minPos = Infinity, nan = 0, zeros = extraZeros;
  for (let i = 0; i < len; i++) {
    const v = values[i];
    if (v - v !== 0) { nan++; continue; }               // NaN, +-inf
    if (v < min) min = v;
    if (v > max) max = v;
    if (v > 0) { if (v < minPos) minPos = v; } else if (v === 0) zeros++;
  }
  const n = len - nan + extraZeros;
  const counts = new Uint32Array(bins);
  if (extraZeros > 0) { if (0 < min) min = 0; if (0 > max) max = 0; }
  if (n === 0) return { bins, log: true, lo: 0, hi: 0, counts, zeros: 0, nan, n: 0 };

  if (min >= 0) {                                       // counts data: log bins over the non-zero values
    if (zeros === n) return { bins, log: true, lo: 0, hi: 0, counts, zeros, nan, n };
    const lo = minPos, hi = max;
    if (hi > lo) binLog(values, lo, hi, counts);
    else counts[0] = n - zeros;                         // a single non-zero value
    return { bins, log: true, lo, hi, counts, zeros, nan, n };
  }

  const lo = min, hi = max, s = hi > lo ? bins / (hi - lo) : 0, last = bins - 1;
  for (let i = 0; i < len; i++) {
    const v = values[i];
    if (v - v === 0) {
      let b = ((v - lo) * s) | 0;
      if (b > last) b = last;
      counts[b]++;
    }
  }
  if (extraZeros > 0) counts[zeroBin(lo, hi, bins)] += extraZeros;
  return { bins, log: false, lo, hi, counts, zeros, nan, n };
}

// log2 of a float32 from its bits: exponent + log2(1 + mantissa) from a table of 2^12 entries, interpolated
// (error ~1e-8); Math.log on every pixel costs about twice as much.
const LUT_BITS = 12, LOW_BITS = 23 - LUT_BITS, LOW_MASK = (1 << LOW_BITS) - 1, LOW_SCALE = 1 / (1 << LOW_BITS);
let lut: Float64Array | null = null;
function log2Table(): Float64Array {
  if (!lut) {
    const n = 1 << LUT_BITS;
    lut = new Float64Array(n + 1);
    for (let j = 0; j <= n; j++) lut[j] = Math.log2(1 + j / n);
  }
  return lut;
}

/** Log-spaced binning of the finite positive values over [lo, hi] (hi > lo). The bin from the approximate log2
 *  is corrected against the bin edges, so a value v is in bin b exactly when edge(b) <= v < edge(b + 1) (the
 *  last bin includes hi), with the edges of binEdge(): percentile estimates stay inside the true value's bin. */
function binLog(values: Float32Array, lo: number, hi: number, counts: Uint32Array): void {
  const bins = counts.length, last = bins - 1, ratio = hi / lo;
  const edges = new Float64Array(bins + 1);
  for (let i = 1; i < bins; i++) edges[i] = lo * Math.pow(ratio, i / bins);
  edges[0] = lo;
  edges[bins] = hi;
  const a = Math.log2(lo), s = bins / Math.log2(ratio), t = log2Table();
  const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
  for (let i = 0, len = values.length; i < len; i++) {
    const v = values[i];
    if (!(v > 0 && v < Infinity)) continue;
    const u = bits[i], e = u >>> 23;
    let l2: number;
    if (e === 0) l2 = Math.log2(v);                     // subnormal
    else {
      const m = u & 0x7fffff, j = m >>> LOW_BITS;
      l2 = e - 127 + t[j] + (m & LOW_MASK) * LOW_SCALE * (t[j + 1] - t[j]);
    }
    let b = ((l2 - a) * s) | 0;
    if (b > last) b = last; else if (b < 0) b = 0;
    while (b > 0 && v < edges[b]) b--;
    while (b < last && v >= edges[b + 1]) b++;
    counts[b]++;
  }
}

/** The linear bin that holds 0 (same arithmetic as the binning loop, so exact zeros land in it). */
function zeroBin(lo: number, hi: number, bins: number): number {
  const s = hi > lo ? bins / (hi - lo) : 0;
  const b = ((0 - lo) * s) | 0;
  return b > bins - 1 ? bins - 1 : b < 0 ? 0 : b;
}

/** Lower edge of bin `i` (i = bins: the last edge, `hi`). */
export function binEdge(h: Histogram, i: number): number {
  if (i <= 0) return h.lo;
  if (i >= h.bins || !(h.hi > h.lo)) return i >= h.bins ? h.hi : h.lo;
  return h.log ? h.lo * Math.pow(h.hi / h.lo, i / h.bins) : h.lo + ((h.hi - h.lo) * i) / h.bins;
}

/** Width of the bin that holds value `v` (0 for a histogram of a single value). */
export function binWidthAt(h: Histogram, v: number): number {
  if (!(h.hi > h.lo)) return 0;
  let b: number;
  if (h.log) b = v > 0 ? Math.floor((Math.log(v / h.lo) / Math.log(h.hi / h.lo)) * h.bins) : 0;
  else b = Math.floor(((v - h.lo) / (h.hi - h.lo)) * h.bins);
  b = Math.min(h.bins - 1, Math.max(0, b));
  return binEdge(h, b + 1) - binEdge(h, b);
}

/** p in [0, 100]. `nonzero`: over the finite non-zero values only (the DP "max %" rule), else over all finite
 *  values with zeros included (the DP "min %" rule). Interpolates linearly between order statistics (numpy's
 *  default); error <= one bin width. 0 when there is no value to take a percentile of. */
export function percentile(h: Histogram, p: number, nonzero: boolean = false): number {
  const N = nonzero ? h.n - h.zeros : h.n;
  if (!(N > 0)) return 0;
  const q = p !== p ? 50 : Math.min(100, Math.max(0, p));
  const r = (q / 100) * (N - 1), k0 = Math.floor(r), f = r - k0;
  const v0 = orderStat(h, k0, N, nonzero);
  if (f === 0 || k0 + 1 >= N) return v0;
  return v0 + f * (orderStat(h, k0 + 1, N, nonzero) - v0);
}

/** Estimate of the k-th smallest value (0-based) of the selected population of N values. */
function orderStat(h: Histogram, k: number, N: number, nonzero: boolean): number {
  if (h.log) {
    if (!nonzero) {
      if (k < h.zeros) return 0;
      k -= h.zeros;
    }
    if (k >= N - (nonzero ? 0 : h.zeros) - 1) return h.hi;        // the maximum is known exactly
    if (k === 0) return h.lo;                                       // so is the smallest non-zero value
    if (!(h.hi > h.lo)) return h.lo;
    const { b, frac } = locate(h.counts, k, -1, 0);
    return h.lo * Math.pow(h.hi / h.lo, (b + frac) / h.bins);
  }
  // linear bins; zeros are inside counts (in the bin holding 0) and excluded from it for `nonzero`
  const zb = nonzero && h.zeros > 0 ? zeroBin(h.lo, h.hi, h.bins) : -1;
  if (k === N - 1 && !(nonzero && h.hi === 0)) return h.hi;
  if (k === 0 && !(nonzero && h.lo === 0)) return h.lo;
  if (!(h.hi > h.lo)) return h.lo;
  const { b, frac } = locate(h.counts, k, zb, zb >= 0 ? h.zeros : 0);
  return h.lo + ((h.hi - h.lo) * (b + frac)) / h.bins;
}

/** Bin holding the k-th value and the position inside it (values spread evenly over the bin). */
function locate(counts: Uint32Array, k: number, skipBin: number, skip: number): { b: number; frac: number } {
  let cum = 0;
  const nb = counts.length;
  for (let b = 0; b < nb; b++) {
    const c = b === skipBin ? counts[b] - skip : counts[b];
    if (c > 0 && k < cum + c) return { b, frac: (k - cum + 0.5) / c };
    cum += c;
  }
  return { b: nb - 1, frac: 1 };
}

export const histogramModule: HistogramModule = { histogram, percentile };
