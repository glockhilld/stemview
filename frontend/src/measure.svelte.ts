// Measuring and comparing what is on screen: profiles (radial, along a line on either view), a pinned reference
// pattern (A, B, A - B), the spectrum of the map. Everything here is computed from images the client has already.
import type { Display, ImageData2D, PointerPos } from "./lib/contracts";
import type { ShownDp, ViewId, Viewer } from "./state.svelte";
import { spectrum } from "./lib/fft";
import { histogram, percentile } from "./lib/histogram";
import { type Curve, type Line, lineAngle, lineLength, lineProfile, radialProfile } from "./lib/profile";
import { fmt } from "./lib/units";

/** Off, around the DP's centre, or along a line on the DP / the map. */
export type Profile = "off" | "radial" | ViewId;
export type Show = "a" | "b" | "diff";

export class Measure {
  profile = $state<Profile>("off");
  line = $state.raw<Record<ViewId, Line | null>>({ dp: null, map: null });
  width = $state(1);                                   // px across the line
  log = $state(true);                                  // y axis of the profile
  ref = $state.raw<{ dp: ShownDp; frames: number; name: string } | null>(null);
  show = $state<Show>("a");
  fft = $state(false);
  bars = $state(true);                                 // scale bars
  private drag: { end: 0 | 1; from: PointerPos } | null = null;

  constructor(private readonly v: Viewer) {}

  /** Another dataset: nothing measured on the old one applies. */
  reset(): void {
    this.line = { dp: null, map: null };
    this.ref = this.drag = null;
    this.show = "a";
    this.fft = false;
  }

  // ---------------------------------------------------------------- reference pattern

  /** What a pattern is divided by to compare it: the frames summed in it (a configured one: the scan's). */
  private frames(dp: ShownDp): number {
    if (dp.query?.reduce === "max") return 1;                          // a maximum is a value of one frame
    const ds = this.v.ds;
    return dp.hdr?.n || this.v.auto?.frames?.[0] || (ds ? ds.shape[0] * ds.shape[1] * ds.n_poses : 1);
  }

  pin(): void {
    const dp = this.v.dp;
    if (dp) this.ref = { dp, frames: this.frames(dp), name: this.v.position.where };
  }

  unpin(): void { this.ref = null; this.show = "a"; }

  /** A, B, A - B in turn. */
  next(): void {
    if (this.ref) this.show = this.show === "a" ? "b" : this.show === "b" ? "diff" : "a";
  }

  /** A sum and a maximum have no difference. */
  comparable = $derived.by(() => !!this.ref && this.ref.dp.query?.reduce === this.v.dp?.query?.reduce);
  /** What is shown of A, B, A - B. */
  view = $derived.by((): Show => (!this.ref || (this.show === "diff" && !this.comparable) ? "a" : this.show));

  /** The pattern on screen: the live one (A), the pinned one (B), or their difference per frame. */
  shown = $derived.by((): ShownDp | null => {
    const a = this.v.dp, b = this.ref;
    if (!a || !b || this.view === "a") return a;
    if (this.view === "b") return b.dp;
    const p = a.image.data, q = b.dp.image.data, na = 1 / this.frames(a), nb = 1 / b.frames, data = new Float32Array(p.length);
    for (let i = 0; i < data.length; i++) data[i] = p[i] * na - q[i] * nb;
    return { image: { ...a.image, data }, hist: histogram(data), hdr: a.hdr };
  });

  /** Display of a difference: symmetric about 0. */
  diffDisplay = $derived.by((): Display | null => {
    if (this.view !== "diff" || !this.shown) return null;
    const h = this.shown.hist, m = Math.max(Math.abs(percentile(h, 0.2)), Math.abs(percentile(h, 99.8)), 1e-6);
    return { cmap: "RdBu_r", vmin: -m, vmax: m, scale: "linear" };
  });

  // ---------------------------------------------------------------- profiles

  setProfile(p: Profile): void {
    this.profile = p;
    if (p === "dp") this.v.setTool("none");
    if (p === "map" && this.v.mode !== "point") this.v.setMode("point");
  }

  private curve(img: ImageData2D | null | undefined, on: ViewId): Curve | null {
    if (!img || this.profile === "off") return null;
    if (this.profile === "radial") return radialProfile(img, this.v.centre, this.v.mask);
    const l = this.line[on];
    return l ? lineProfile(img, l, this.width) : null;
  }

  /** The curves of the profile: the image on screen; for patterns also the pinned one, then both per frame. */
  curves = $derived.by((): { curve: Curve; color?: string }[] => {
    if (this.profile === "map") { const c = this.curve(this.fft ? null : this.v.mapImage, "map"); return c ? [{ curve: c }] : []; }
    const a = this.view === "diff" ? this.shown : this.v.dp, b = this.view === "diff" ? null : this.ref, c = this.curve(a?.image, "dp");
    if (!c || !a) return [];
    if (!b) return [{ curve: c }];
    const d = this.curve(b.dp.image, "dp")!, per = (q: Curve, n: number) => ({ x: q.x, y: q.y.map((y) => y / n) });
    return [{ curve: per(c, this.frames(a)) }, { curve: per(d, b.frames), color: "#ff9f43" }];
  });

  /** Units of the profile's x axis: per px of the image. */
  axis = $derived.by((): { per: number; unit: string } => {
    const c = this.v.calib;
    if (this.profile === "map") return c?.scan_step ? { per: c.scan_step, unit: c.scan_unit } : { per: 1, unit: "px" };
    return { per: this.v.k.f, unit: this.v.k.u };
  });

  /** Length, angle and, on a pattern, the lattice spacing of the line. */
  lineText = $derived.by(() => {
    if (this.profile !== "dp" && this.profile !== "map") return "";
    const l = this.line[this.profile];
    if (!l) return `drag a line on the ${this.profile === "dp" ? "diffraction pattern" : "map"}`;
    const L = lineLength(l), { per, unit } = this.axis;
    const d = this.profile === "dp" ? spacing(L * (this.v.calib?.inv_nm_per_px ?? 0)) : "";
    return `${fmt(L * per)} ${unit}${unit === "px" ? "" : ` (${L.toFixed(1)} px)`} · ${lineAngle(l).toFixed(1)}°${d && ` · ${d}`}`;
  });

  /** The line's true length calibrates: nm on the map, a lattice spacing in Å on the pattern. */
  known(value: number): void {
    const p = this.profile, l = p === "dp" || p === "map" ? this.line[p] : null, L = l ? lineLength(l) : 0;
    if (!(L > 0 && value > 0)) return;
    const round = (x: number) => +x.toPrecision(5);
    this.v.setCalib(p === "map" ? { scan_step: round(value / L) } : { k_per_px: round(10 / value / L), k_unit: "1/nm" });
  }

  /** Pointer on a view whose line is edited: near an end it moves, elsewhere a new line starts. */
  down(on: ViewId, p: PointerPos): void {
    const l = this.line[on], near = this.v.views[on]?.viewInfo().px(8) ?? 0;
    const hit = (y: number, x: number) => Math.hypot(p.y - y, p.x - x) <= near;
    this.drag = l && hit(l.y1, l.x1) ? { end: 1, from: { x: l.x0, y: l.y0, inside: true } }
      : l && hit(l.y0, l.x0) ? { end: 0, from: { x: l.x1, y: l.y1, inside: true } } : { end: 1, from: p };
  }

  move(on: ViewId, p: PointerPos): void {
    const d = this.drag;
    if (!d) return;
    const [a, b] = d.end ? [d.from, p] : [p, d.from];
    this.line = { ...this.line, [on]: { y0: a.y, x0: a.x, y1: b.y, x1: b.x } };
  }

  up(): void { this.drag = null; }

  // ---------------------------------------------------------------- the map's values
  mapHist = $derived.by(() => { const L = this.v.mapImage; return L ? L.hist ?? histogram(L.data) : null; });

  // ---------------------------------------------------------------- spectrum of the map

  private last: ImageData2D | null = null;
  /** Not of coarse previews, whose steps would look like a lattice: until the exact map is there, the last one stays. */
  spec = $derived.by((): ImageData2D | null => {
    const v = this.v, L = v.mapImage;
    if (!this.fft || !L) return (this.last = null);
    return v.live && v.mapLayer === "__virtual" && v.live.state !== "exact" ? this.last : (this.last = spectrum(L));
  });
  specDisplay = $derived.by((): Display => {
    const h = this.spec && histogram(this.spec.data);
    return { cmap: "inferno", scale: "log", vmin: h ? percentile(h, 50) : 0, vmax: h ? Math.max(percentile(h, 99.99), 1e-6) : 1 };
  });
  /** 1 / (map length) per pixel of the spectrum. */
  specAxis = $derived.by((): { per: number; unit: string } => {
    const c = this.v.calib, n = this.spec?.width ?? 1;
    return c?.scan_step ? { per: 1 / (n * c.scan_step), unit: `1/${c.scan_unit}` } : { per: 1 / n, unit: "1/px" };
  });

  specReadout(p: PointerPos | null): string {
    const s = this.spec;
    if (!p?.inside || !s) return "";
    const { per, unit } = this.specAxis, fy = (Math.floor(p.y) - s.height / 2) * per, fx = (Math.floor(p.x) - s.width / 2) * per, f = Math.hypot(fy, fx);
    return `f (${fmt(fx)}, ${fmt(fy)}) ${unit}  |f| ${fmt(f)}${f ? `  period ${fmt(1 / f)} ${unit.slice(2)}` : ""}  ${fmt(s.data[Math.floor(p.y) * s.width + Math.floor(p.x)])}`;
  }
}

/** "d 1.92 Å" for a length k in 1/nm. */
export const spacing = (k: number) => (k > 0 && Number.isFinite(k) ? `d ${fmt(10 / k)} Å` : "");
