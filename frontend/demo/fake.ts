// Fake data for the UI demo: a 128 x 128 DP with a hexagonal spot pattern, overlay primitives, info tables, a
// strain-like map, a mask and a PerfModule fed with random samples.
import type { Metric, MetricStats, PerfModule } from "../src/lib/contracts";
import type { Calib, DetectorPreset, OverlayGroup, Prim, Table } from "../src/lib/protocol";

export const SIG: [number, number] = [128, 128];
export const GRID: [number, number] = [48, 64];
export const GRID0: [number, number, number, number] = [12, 60, 30, 94];   // pose-0 scan coordinates
export const CALIB: Calib = {
  centre: [63.6, 64.2], k_per_px: 0.44, k_unit: "mrad", ht_kv: 20, mrad_per_px: 0.44, inv_nm_per_px: 0.1754,
  scan_step: 0.5, scan_unit: "nm",
};

let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

export interface Spot { key: number; h: number; k: number; y: number; x: number; fy: number; fx: number; g: number; I: number; used: boolean; resid: number }

const G1: [number, number] = [0, 24], G2: [number, number] = [21, 12];
export const SPOTS: Spot[] = [];
for (let h = -3; h <= 3; h++) for (let k = -3; k <= 3; k++) {
  if (!h && !k) continue;
  const dy = h * G1[0] + k * G2[0], dx = h * G1[1] + k * G2[1], g = Math.hypot(dy, dx);
  if (g > 50) continue;
  const y = CALIB.centre[0] + dy, x = CALIB.centre[1] + dx;
  const fy = y + 0.7 * gauss(), fx = x + 0.7 * gauss();
  SPOTS.push({ key: 0, h, k, y, x, fy, fx, g, I: 4000 * Math.exp(-g / 18) * (0.7 + 0.6 * rnd()), used: g < 45,
               resid: Math.hypot(fy - y, fx - x) });
}
SPOTS.sort((a, b) => a.g - b.g || Math.atan2(a.y - 64, a.x - 64) - Math.atan2(b.y - 64, b.x - 64));
SPOTS.forEach((s, i) => { s.key = i; });
SPOTS[4].resid = 2.6;                                       // a warn cell

export const OVERLAY_GROUPS: OverlayGroup[] = [
  { id: "fitted disks", visible: true }, { id: "model", visible: true }, { id: "displacement", visible: true },
  { id: "labels", visible: true }, { id: "bg annulus", visible: false },
];

export const PRIMS: Prim[] = [
  { kind: "circle", group: "bg annulus", style: "muted", cy: CALIB.centre[0], cx: CALIB.centre[1], r: 56, dash: true },
  ...SPOTS.flatMap((s): Prim[] => [
    { kind: "circle", group: "fitted disks", style: s.used ? "primary" : "muted", key: s.key, cy: s.fy, cx: s.fx, r: 6, dash: !s.used },
    { kind: "marker", group: "fitted disks", style: s.used ? "primary" : "muted", key: s.key, cy: s.fy, cx: s.fx, shape: "plus" },
    { kind: "marker", group: "model", style: "accent", key: s.key, cy: s.y, cx: s.x, shape: "cross" },
    { kind: "vector", group: "displacement", style: "secondary", cy: s.y, cx: s.x, dy: s.fy - s.y, dx: s.fx - s.x },
    { kind: "label", group: "labels", style: "fg", key: s.key, cy: s.fy - 7, cx: s.fx + 6, text: String(s.key) },
  ]),
  { kind: "marker", group: "model", style: "warn", cy: 20, cx: 108, shape: "dot", key: "hot" },
  { kind: "label", group: "model", style: "warn", cy: 16, cx: 92, text: "hot px" },
];

export const PRESETS: DetectorPreset[] = [
  { name: "strain spots", det: { kind: "spots", points: SPOTS.filter((s) => s.used).map((s) => [s.y, s.x]), r: 5 } },
  { name: "HAADF ring", det: { kind: "ring", r0: 52, r1: 63 } },
];

export const TABLES: Table[] = [
  {
    kind: "kv", title: "strain at pixel", note: null, rows: [
      { label: "εxx", value: 0.42, sigma: 0.05, unit: "%", digits: 2, signed: true, warn: false },
      { label: "εyy", value: -0.13, sigma: 0.06, unit: "%", digits: 2, signed: true, warn: false },
      { label: "εxy", value: 0.02, sigma: 0.03, unit: "%", digits: 2, signed: true, warn: false },
      { label: "θ", value: 0.31, unit: "°", digits: 2, signed: true, warn: false },
      { label: "|g₁|", value: 24.0, unit: "k", digits: 1, signed: false, warn: false },
      { label: "fit", value: "ok", unit: "", digits: 0, signed: false, warn: false },
      { label: "resid", value: 2.6, unit: "px", digits: 1, signed: false, warn: true },
      { label: "drift", value: null, unit: "nm", digits: 2, signed: false, warn: false },
    ],
  },
  {
    kind: "table", title: "spots", key_label: "spot", note: "muted: |g| > 45 px, not used in the fit",
    columns: [
      { name: "#", unit: "", digits: 0 }, { name: "hk", unit: "", digits: 0 }, { name: "|g|", unit: "k", digits: 1 },
      { name: "I", unit: "", digits: 0 }, { name: "resid", unit: "px", digits: 2 },
    ],
    rows: SPOTS.map((s) => ({
      key: s.key, cells: [s.key, `${s.h} ${s.k}`, s.g, s.I, s.resid], style: s.used ? null : "muted",
      warn: s.resid > 1.5 ? [4] : [],
    })),
  },
];

/** DP image (counts): central disk, spots, diffuse background, noise. */
export function dpImage(): Float32Array {
  const [sy, sx] = SIG, img = new Float32Array(sy * sx), [cy, cx] = CALIB.centre;
  const disks = [{ y: cy, x: cx, I: 9000 }, ...SPOTS.map((s) => ({ y: s.fy, x: s.fx, I: s.I }))];
  for (let i = 0; i < sy; i++) for (let j = 0; j < sx; j++) {
    const y = i + 0.5, x = j + 0.5;                          // pixel centre
    let v = 400 / (1 + ((y - cy - .5) ** 2 + (x - cx - .5) ** 2) / 300);
    for (const d of disks) {
      const r = Math.hypot(y - d.y - 0.5, x - d.x - 0.5);
      v += d.I / (1 + Math.exp((r - 5) * 2.2));
    }
    img[i * sx + j] = Math.max(0, v * (1 + 0.08 * gauss()));
  }
  return img;
}

/** Mask codes: a beam-stop arm (2) from the top edge to the centre, two inpainted dead columns (1). */
export function mask(): Uint8Array {
  const [sy, sx] = SIG, m = new Uint8Array(sy * sx);
  for (let i = 0; i < 58; i++) for (let j = 60; j < 69; j++) m[i * sx + j] = 2;
  for (let i = 0; i < sy; i++) { m[i * sx + 100] = 1; m[i * sx + 101] = 1; }
  return m;
}

/** A strain-like map (%). */
export function mapImage(): Float32Array {
  const [ny, nx] = GRID, a = new Float32Array(ny * nx);
  for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++)
    a[i * nx + j] = 0.45 * Math.sin(j / 7) * Math.cos(i / 9) + 0.15 * (j / nx - 0.5) + 0.03 * gauss();
  return a;
}

/** A PerfModule fed with random samples every 250 ms. */
export function fakePerf(): PerfModule & { stop(): void } {
  const metrics: Metric[] = ["dp.client", "dp.server", "dp.network", "display.update", "layer.switch", "frame"];
  const typical: Record<Metric, number> = {
    "dp.client": 4.5, "dp.server": 11, "dp.network": 2.5, "display.update": 2.2, "layer.switch": 19, frame: 16.6,
  };
  const data = Object.fromEntries(metrics.map((m) => [m, [] as number[]])) as Record<Metric, number[]>;
  const subs = new Set<() => void>();
  const pct = (s: number[], p: number) => s[Math.min(s.length - 1, Math.round((p / 100) * (s.length - 1)))];
  const perf = {
    enabled: false,
    record(m: Metric, ms: number) { data[m].push(ms); if (data[m].length > 200) data[m].shift(); },
    stats() {
      return Object.fromEntries(metrics.map((m) => {
        const d = data[m], s = [...d].sort((a, b) => a - b);
        return [m, d.length ? { last: d[d.length - 1], p50: pct(s, 50), p95: pct(s, 95), n: d.length }
                            : { last: NaN, p50: NaN, p95: NaN, n: 0 }];
      })) as Record<Metric, MetricStats>;
    },
    subscribe(fn: () => void) { subs.add(fn); return () => { subs.delete(fn); }; },
    stop() { clearInterval(timer); },
  };
  const timer = setInterval(() => {
    for (const m of metrics) {
      const spike = rnd() < 0.06 ? 2.2 : 1;
      perf.record(m, typical[m] * (0.55 + 0.8 * rnd()) * spike);
    }
    for (const fn of subs) fn();
  }, 250);
  return perf;
}

// ------------------------------------------------------------------ colormaps (demo only; lib/gl owns the real ones)
const STOPS: Record<string, string[]> = {
  inferno: ["#000004", "#420a68", "#932667", "#dd513a", "#fca50a", "#fcffa4"],
  viridis: ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
  gray: ["#000000", "#ffffff"],
  magma: ["#000004", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"],
  RdBu_r: ["#2166ac", "#67a9cf", "#f7f7f7", "#ef8a62", "#b2182b"],
  PiYG: ["#8e0152", "#de77ae", "#f7f7f7", "#7fbc41", "#276419"],
};
export const CMAPS = Object.keys(STOPS);

export function lut(name: string): Uint8Array {
  const st = (STOPS[name] ?? STOPS.gray).map((h) => [1, 3, 5].map((o) => parseInt(h.slice(o, o + 2), 16)));
  const out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (st.length - 1), a = Math.min(st.length - 2, Math.floor(t)), f = t - a;
    for (let c = 0; c < 3; c++) out[3 * i + c] = Math.round(st[a][c] * (1 - f) + st[a + 1][c] * f);
  }
  return out;
}

/** Colour a float image into an offscreen canvas. */
export function bitmap(data: Float32Array, w: number, h: number, cmap: string, vmin: number, vmax: number,
                       scale: "linear" | "log" | "sqrt" = "linear"): HTMLCanvasElement {
  const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
  const c = cv.getContext("2d")!, id = c.createImageData(w, h), L = lut(cmap);
  const tf = (v: number) => scale === "log" ? Math.log1p(Math.max(v, 0)) : scale === "sqrt" ? Math.sqrt(Math.max(v, 0)) : v;
  const a = tf(vmin), b = tf(vmax), inv = 255 / ((b - a) || 1);
  for (let i = 0; i < w * h; i++) {
    let q = ((tf(data[i]) - a) * inv) | 0; q = q < 0 ? 0 : q > 255 ? 255 : q;
    id.data[4 * i] = L[3 * q]; id.data[4 * i + 1] = L[3 * q + 1]; id.data[4 * i + 2] = L[3 * q + 2]; id.data[4 * i + 3] = 255;
  }
  c.putImageData(id, 0, 0);
  return cv;
}

export function gradientCss(cmap: string): string {
  return `linear-gradient(90deg, ${(STOPS[cmap] ?? STOPS.gray).join(", ")})`;
}

export function percentile(a: Float32Array, p: number): number {
  const s = Array.from(a).filter(Number.isFinite).sort((x, y) => x - y);
  return s.length ? s[Math.min(s.length - 1, Math.max(0, Math.round((p / 100) * (s.length - 1))))] : 0;
}
