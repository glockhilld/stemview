// App state and interaction: datasets, the real-space map and
// its selection (point / ROI), the diffraction pattern and its overlays, the info panel and virtual images. The
// panels render this state and forward pointer events to the methods here; nothing in this module touches the
// DOM except through the view handles the panels register (`views`).
//
// Rules: hover = live DP, click = lock / unlock, arrows move the lock (Shift x10), Esc unlocks; ROI
// mode drags a rectangle (or fixed size: the ROI follows the cursor); every DP request goes through the dataset's
// socket (latest wins, LRU cache); a dataset switch closes the socket first and drops late REST answers
// (generation counter + AbortController).

import { flushSync } from "svelte";
import type {
  DetectorInfo, Display, DpFrame, DpQuery, Histogram, ImageData2D, LayerImage, PointerPos, Scale, SocketHandlers, SocketStatus,
  VirtualFrame, ViewHash, ViewInfo,
} from "./lib/contracts";
import type {
  Calib, CalibValues, ComInfo, ComMap, ComRequest, DatasetMeta, Detector, DetectorPart, DetectorPreset, DpHeader, ErrorHeader, KeptHeader, Key,
  KUnit, LayerInfo, MapDisplay, Prim, Rect, RotationFit, Table,
} from "./lib/protocol";
import type { DrawStats } from "./lib/gl/renderer";
import type { PillState } from "./lib/ui/StatusPill.svelte";
import { keyAt, sameKey, withDetectorDefaults } from "./lib/overlay/draw";
import { availableUnits, defaultUnit, detectorText, fmt, kfmt, resolveK } from "./lib/units";
import { histogram, percentile } from "./lib/histogram";
import { perf } from "./lib/perf";
import { packBits, within } from "./lib/profile";
import { CalibTool } from "./calibration.svelte";
import { Measure, spacing } from "./measure.svelte";

// ------------------------------------------------------------------ types

/** What the app needs of a DatasetSocket (lib/socket.ts). */
export interface SocketLike {
  requestDp(q: DpQuery): void;
  prefetch(qs: DpQuery[]): void;
  cancelDp(): void;
  requestVirtual(what: Detector[] | ComRequest, inpaint: boolean): number;
  requestPreview(what: Detector[] | ComRequest, inpaint: boolean): number;
  setCalib(values: CalibValues): void;
  cancelVirtual(): void;
  keep(image: number): number;
  drop(layer: string): void;
  close(): void;
}

/** REST, socket and URL hash (lib/api.ts, lib/socket.ts, lib/hash.ts); tests inject fakes. */
export interface Deps {
  fetchDatasets(): Promise<DatasetMeta[]>;
  fetchLayer(ds: string, layer: string, signal?: AbortSignal): Promise<LayerImage>;
  fetchDetector(ds: string, sig: [number, number], signal?: AbortSignal): Promise<DetectorInfo>;
  fetchOverlay(ds: string, signal?: AbortSignal): Promise<Prim[]>;
  createSocket(ds: DatasetMeta, h: SocketHandlers): SocketLike;
  readHash(): ViewHash;
  writeHash(v: ViewHash): void;
}

/** The parts of an ImageView (bind:this) the state drives. */
export interface ViewHandle {
  flush(): void;
  fit(): void;
  viewInfo(): ViewInfo;
}

export type ViewId = "map" | "dp";
export type Mode = "point" | "roi" | "range";      // range: every position whose value on the map lies between two limits
/** The positions picked by value: their pattern is asked for like that of an ROI. */
export interface Picked { lo: number; hi: number; layer: string; of: string; on: Uint8Array; n: number; rect: Rect | null; mask: string }
export type Tool = string;                         // "none" | "ring" | "disk" | "rect" | "preset:<i>"
export interface MapImage extends ImageData2D { range: [number, number]; hist?: Histogram }
export interface LayerDisp { cmap: string; vmin: number; vmax: number }
/** The DP on screen: a frame (hdr) or the PACBED (hdr null). */
export interface ShownDp {
  image: ImageData2D; hist: Histogram; hdr: DpHeader | null;
  query?: DpQuery;                                 // what was asked for: poses, inpainting, sum or maximum
  pick?: Picked | null;                            // the positions, if they were picked by value
}
/** What is computed from the detector's pixels: their sum, or a map of the pattern's centre of mass in them. */
export type Quantity = "sum" | ComMap;
interface Live {
  name: string; state: "preview" | "partial" | "exact"; rid: number | null; display: MapDisplay; com?: ComInfo;
}
interface Pix { y: number; x: number }

export const VIRTUAL_LIVE = "__virtual";        // layer id of the current detector's virtual image (not kept yet)
const VIRTUAL_GROUP = "virtual";
const DP = { scale: "log" as Scale, cmap: "inferno", minPct: 50, maxPct: 99.8 };       // display of patterns to start with
const COUNTS: MapDisplay = { cmap: "gray", symmetric: false, unit: "counts", range: null };

const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const pix = (p: { x: number; y: number }): Pix => ({ y: Math.floor(p.y), x: Math.floor(p.x) });
/** Numbers as a URL keeps them, to compare detectors. */
const figures = (_: string, v: unknown) => (typeof v === "number" ? +v.toPrecision(6) : v);
const area = (r: Rect) => (r.y1 - r.y0) * (r.x1 - r.x0);
const sameRect = (a: Rect | null, b: Rect | null) =>
  !!a && !!b && a.y0 === b.y0 && a.y1 === b.y1 && a.x0 === b.x0 && a.x1 === b.x1;
const isAbort = (e: unknown) => e instanceof DOMException && e.name === "AbortError";
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Layer display defaults: the server's 0.5-99.5 % range, symmetric about 0 for symmetric layers. */
export function defaultDisp(meta: LayerInfo | MapDisplay | undefined, range: [number, number]): LayerDisp {
  const cmap = meta?.cmap ?? "gray";
  let [lo, hi] = range;
  if (!Number.isFinite(lo)) lo = 0;
  if (!Number.isFinite(hi)) hi = lo + 1;
  if (meta?.symmetric) { const a = Math.max(Math.abs(lo), Math.abs(hi)); return { cmap, vmin: -a, vmax: a }; }
  return { cmap, vmin: lo, vmax: hi };
}

/** The DP display range from the histogram: max % over the non-zero pixels, min % over all. */
export function dpRange(h: Histogram, minPct: number, maxPct: number): { vmin: number; vmax: number } {
  const hi = percentile(h, maxPct, true), lo = percentile(h, minPct, false);
  return { vmin: Math.min(lo, hi * 0.5), vmax: Math.max(hi, 1e-6) };
}

/** The four arrow-key neighbours of a selection, kept inside the grid (fewer at the edges). */
export function neighbours(s: Rect, shape: [number, number]): Rect[] {
  const [H, W] = shape, h = s.y1 - s.y0, w = s.x1 - s.x0, out: Rect[] = [];
  for (const [dy, dx] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
    const y0 = clamp(s.y0 + dy, 0, H - h), x0 = clamp(s.x0 + dx, 0, W - w);
    if (y0 !== s.y0 || x0 !== s.x0) out.push({ y0, x0, y1: y0 + h, x1: x0 + w });
  }
  return out;
}

/** `deg` + `by`, in (-180, 180]. */
export const turned = (deg: number, by: number) => +(180 - ((((180 - deg - by) % 360) + 360) % 360)).toFixed(2);
const pickDisplay = ({ cmap, symmetric, unit }: MapDisplay) => ({ cmap, symmetric, unit });

// ------------------------------------------------------------------ the viewer

export class Viewer {
  // server and datasets
  datasets = $state.raw<DatasetMeta[]>([]);
  ds = $state.raw<DatasetMeta | null>(null);
  status = $state.raw<SocketStatus>({ state: "connecting" });
  error = $state<string | null>(null);              // last request error (pill), cleared by the next answer
  failed = $state<string | null>(null);             // the page could not start (no dataset list)

  // real space
  layerList = $state.raw<LayerInfo[]>([]);
  layerId = $state<string | null>(null);
  mapImage = $state.raw<MapImage | null>(null);
  /** Layer whose image is in mapImage (differs from layerId while a newly selected layer loads). */
  mapLayer = $state<string | null>(null);
  disp = $state<Record<string, LayerDisp>>({});
  loadingLayer = $state<string | null>(null);
  mode = $state<Mode>("point");
  sel = $state.raw<Rect | null>(null);
  locked = $state(false);
  roiFixed = $state(false);
  roi = $state({ y0: 0, x0: 0, h: 16, w: 16 });
  roiDrag = $state.raw<{ a: Pix; b: Pix } | null>(null);
  rsReadout = $state("");
  pick = $state.raw<Picked | null>(null);

  // diffraction
  dpSource = $state("all");                          // "all" | "p<k>" | "pacbed" | "max"
  inpaint = $state(true);
  dpScale = $state<Scale>(DP.scale);
  dpCmap = $state(DP.cmap);
  minPct = $state(DP.minPct);
  maxPct = $state(DP.maxPct);
  /** Contrast limits set by hand; null: the percentiles, for every pattern anew. */
  dpFixed = $state.raw<{ vmin: number; vmax: number } | null>(null);
  dp = $state.raw<ShownDp | null>(null);
  /** The DP the info panel describes: `dp`, assigned after the DP is drawn (tables update right after). */
  info = $state.raw<ShownDp | null>(null);
  pacbed = $state.raw<ShownDp | null>(null);
  mask = $state.raw<Uint8Array | null>(null);
  dpReadout = $state("");

  // overlays and k
  staticPrims = $state.raw<Prim[]>([]);
  groups = $state<Record<string, boolean>>({});
  vectorScale = $state(10);
  showMask = $state(false);
  showAxes = $state(false);
  kUnit = $state<KUnit>("mrad");
  hoverKey = $state<Key | null>(null);

  // virtual detector
  tool = $state<Tool>("none");
  det = $state.raw<Detector | null>(null);
  /** Shapes combined with the one being drawn (`det`, which counts `sign` times). */
  parts = $state.raw<DetectorPart[]>([]);
  sign = $state(1);
  /** The ring is only this part of a circle, in degrees; null: all of it. */
  segment = $state.raw<{ a0: number; a1: number } | null>(null);
  quantity = $state<Quantity>("sum");
  /** Options of the CoM maps; rotation and flip belong to the calibration. */
  com = $state({ descan: true, highpass: 0, pose: 0 });
  /** The rotation that fits the CoM of this dataset, from the last exact map. */
  rotationFit = $state.raw<RotationFit | null>(null);
  /** The open calibration tool. */
  cal = $state.raw<CalibTool | null>(null);
  /** The job being computed. `shown`: its image was shown (it is not again once the user picked another map);
   *  `over`: rows not computed yet keep the pixels of the preview shown before. */
  virt = $state.raw<{ rid: number; preview: boolean; shown: boolean; over: boolean } | null>(null);
  /** What the map VIRTUAL_LIVE holds: a coarse preview, an image being computed, or the finished one.
   *  `rid`: its request, null once the connection that computed it is gone (the server cannot keep it then). */
  live = $state.raw<Live | null>(null);
  /** A keep request on its way: the image it is about. */
  private keeping = $state.raw<{ rid: number; image: MapImage; disp: LayerDisp } | null>(null);
  /** What the server made of the mean pattern: frames summed, bright-field disk, detector presets. */
  auto = $state.raw<Pick<DetectorInfo, "frames" | "fit" | "detectors"> | null>(null);
  vdProg = $state("");
  vdProgress = $state<number | null>(null);

  /** Profiles, reference pattern, spectrum. */
  readonly m = new Measure(this);

  /** View handles registered by the panels (bind:this on ImageView). */
  views: Partial<Record<ViewId, ViewHandle>> = {};

  // plain (non-reactive) bookkeeping
  private socket: SocketLike | null = null;
  private gen = 0;                                   // bumped by every dataset switch
  private abort: AbortController | null = null;
  private layers = new Map<string, MapImage>();      // layer cache of the open dataset
  private layerFetch = new Map<string, Promise<MapImage>>();
  private groupPref: Record<string, boolean> = {};   // overlay group choices, kept across datasets
  private kPref: string | null = null;
  private hoverRS: Pix | null = null;
  private roiMove = false;
  private vdDrag: { r?: number; p?: PointerPos; moved?: boolean } | null = null;
  private livePrev: string | null = null;            // layer shown before the live image
  private dropped: Tool | null = null;               // the preset that a CoM map switched off
  private liveOf: Detector[] | ComRequest | null = null;   // what the live image is of (the tool may be off by now)
  private previewT = new Map<number, number>();      // rid -> performance.now() of the drag event
  private hoverT = 0;                                // performance.now() of the hover that issued the request
  private reqLag = 0;                                // hover -> requestDp (ms) of the latest request
  private lastFrame: Record<ViewId, number> = { map: 0, dp: 0 };

  constructor(private deps: Deps) {}

  // ================================================================ derived state

  calib = $derived(this.ds?.calib ?? null);
  centre = $derived<[number, number]>(this.ds?.calib?.centre ?? [0, 0]);
  sig = $derived<[number, number]>(this.ds?.sig ?? [0, 0]);
  units = $derived<KUnit[]>(this.ds ? availableUnits(this.ds.calib) : ["px"]);
  k = $derived(this.ds ? resolveK(this.ds.calib, this.kUnit) : { f: 1, u: "px" as KUnit, d: 1 });
  presets = $derived<DetectorPreset[]>([...(this.ds?.detectors ?? []), ...(this.auto?.detectors ?? [])]);
  preset = $derived<DetectorPreset | null>(this.tool.startsWith("preset:") ? this.presets[+this.tool.slice(7)] ?? null : null);

  /** Static primitives + those of the shown DP's result. */
  prims = $derived.by((): Prim[] => {
    const own = this.m.view === "diff" ? null : this.m.shown?.hdr?.result?.prims;
    return own?.length ? [...this.staticPrims, ...own] : this.staticPrims;
  });
  tables = $derived<Table[]>(this.info?.hdr?.result?.tables ?? []);

  mapDisplay = $derived.by((): Display => {
    const d = this.mapLayer ? this.disp[this.mapLayer] : undefined;
    return d ? { cmap: d.cmap, vmin: d.vmin, vmax: d.vmax, scale: "linear" } : { cmap: "gray", vmin: 0, vmax: 1, scale: "linear" };
  });
  /** The detector with everything combined in it. */
  whole = $derived.by((): Detector | null => {
    const all = [...this.parts, ...(this.det && this.det.kind !== "combine" ? [{ det: this.det, weight: this.sign }] : [])];
    return all.length > 1 || all[0]?.weight === -1 ? { kind: "combine", parts: all } : all[0]?.det ?? null;
  });

  dpDisplay = $derived.by((): Display => {
    const h = this.m.shown?.hist;
    if (this.m.diffDisplay) return this.m.diffDisplay;
    if (this.dpFixed) return { cmap: this.dpCmap, scale: this.dpScale, ...this.dpFixed };
    const r = h ? dpRange(h, this.minPct, this.maxPct) : { vmin: 0, vmax: 1 };
    return { cmap: this.dpCmap, scale: this.dpScale, ...r };
  });

  /** Metadata of the shown layer (mapLayer): readout, colorbar and display controls follow what is drawn. */
  layerMeta = $derived<LayerInfo | undefined>(this.mapLayer !== VIRTUAL_LIVE ? this.layerList.find((l) => l.id === this.mapLayer)
    : this.live ? { id: VIRTUAL_LIVE, name: this.live.name, group: "", ...pickDisplay(this.live.display) } : undefined);
  canKeep = $derived(this.live?.state === "exact" && this.live.rid != null && !this.virt && !this.keeping && this.status.state === "live");
  mapName = $derived(this.layerMeta?.name ?? (this.mapLayer === VIRTUAL_LIVE ? "virtual image" : this.mapLayer ?? ""));
  /** The mean pattern: the whole scan, or how much of it. */
  pacbedName = $derived.by(() => {
    const f = this.auto?.frames;
    return f && f[0] < f[1] ? `mean DP (${f[0]} of ${f[1]} frames)` : "PACBED (whole scan)";
  });
  mapUnit = $derived(this.layerMeta?.unit ?? "");

  dsSummary = $derived.by(() => {
    const ds = this.ds;
    if (!ds) return "";
    const c = ds.calib;
    return `scan ${ds.shape[0]}×${ds.shape[1]}${ds.scan_from ? ` (${ds.scan_from})` : ""} · ${ds.n_poses} pose(s) · ` +
      (c.k_per_px ? `${+c.k_per_px.toPrecision(5)} ${c.k_unit}/px${c.source?.k_per_px === "file" ? " (from the file)" : ""}` : "k uncalibrated") + (c.ht_kv ? ` · ${c.ht_kv} kV` : "") +
      ` · centre (${c.centre.map((v) => v.toFixed(1)).join(", ")})`;
  });

  sources = $derived.by(() => {
    const n = this.ds?.n_poses ?? 1;
    const out = [{ value: "all", label: n > 1 ? `sum of ${n} poses (aligned)` : "frame" }];
    if (n > 1) for (let k = 0; k < n; k++) out.push({ value: `p${k}`, label: `pose ${k} only` });
    out.push({ value: "pacbed", label: this.pacbedName }, { value: "max", label: "maximum of frames" });
    return out;
  });

  pill = $derived.by((): { state: PillState; message?: string } => {
    if (this.failed) return { state: "failed", message: this.failed };
    const s = this.status;
    if (this.error && s.state === "live") return { state: "error", message: this.error };
    return { state: s.state, message: s.message };
  });

  /** Virtual detector parameters in the k unit (the preset's name is on its button). */
  vdText = $derived.by(() => {
    const d = this.quantity === "sum" ? this.whole : this.det;
    if (d && this.ds) return detectorText(d, this.ds.calib, this.kUnit);
    return this.tool !== "none" ? "drag on the DP" : this.quantity !== "sum" ? this.live?.com?.region ?? "" : "";
  });
  /** Detector and job status for the DP readout line (shown while the pointer is not reading k there). */
  vdLine = $derived.by(() => {
    const parts = [];
    if (this.tool !== "none") parts.push(`virtual detector${this.preset ? ` ${this.preset.name}` : ""}: ${this.vdText}`);
    if (this.vdProg) parts.push(this.vdProg);
    return parts.join(" · ");
  });

  /** Short job status for the toolbar ("42 %", "live", "done", "failed", "cancelled"); the full text is in vdLine. */
  vdBadge = $derived(this.virt?.preview || this.live?.state === "preview" && !this.virt ? "live" : this.virt ? (this.vdProgress != null && this.vdProg !== "starting…" ? `${this.vdProgress} %` : "starting…")
    : this.vdProg.startsWith("done") ? "done" : this.vdProg.split(":")[0]);

  /** Info panel position lines. */
  position = $derived.by((): { where: string; detail: string; merged: boolean } => {
    const dp = this.info;
    if (!dp) return { where: "hover the map", detail: "", merged: false };
    const hdr = dp.hdr;
    const fit = this.auto?.fit;
    if (!hdr) return { where: this.pacbedName, merged: false, detail: !fit ? "" : fit.ok
      ? `bright-field disk: r ${fit.radius.toFixed(1)} px at (${fit.centre.map((c) => c.toFixed(1)).join(", ")})`
      : `no bright-field disk: ${fit.reason}` };
    const g = this.ds?.grid ?? [0, 0, 0, 0], a = area(hdr);
    const picked = dp.pick, max = dp.query?.reduce === "max";
    const where = picked ? `${picked.n} position${picked.n === 1 ? "" : "s"} with ${picked.of} ${fmt(picked.lo)} to ${fmt(picked.hi)}` : a === 1 ? `grid (y ${hdr.y0}, x ${hdr.x0}) · pose0 scan (${hdr.y0 + g[0]}, ${hdr.x0 + g[2]})`
      : a === (this.ds?.shape[0] ?? 0) * (this.ds?.shape[1] ?? 0) ? "whole scan" : `ROI y ${hdr.y0}–${hdr.y1 - 1}, x ${hdr.x0}–${hdr.x1 - 1} (${a} px)`;
    const detail = `${max ? "maximum of " : ""}${hdr.n} frames · ${max ? "" : `${Math.round(hdr.total)} counts · `}${hdr.ms} ms`;
    const merged = /^p\d/.test(this.dpSource) && (this.ds?.n_poses ?? 1) > 1 && !!hdr.result;
    return { where, detail, merged };
  });
  /** "ROI: values per pixel only": a rectangle, a dataset with plugins, and no result. */
  roiNote = $derived(!!this.info?.hdr && area(this.info.hdr) > 1 && !this.info.hdr.result && !!this.ds?.plugins?.length);

  // ================================================================ boot and datasets

  async boot(): Promise<void> {
    let list: DatasetMeta[];
    try {
      list = await this.deps.fetchDatasets();
    } catch (e) {
      console.error(e);
      this.failed = errText(e);
      return;
    }
    this.datasets = list;
    let want = this.deps.readHash();
    if (want.ds && !list.some((d) => d.id === want.ds)) {            // its detector and limits mean nothing elsewhere
      const { ds: _, det: _d, com: _c, map: _m, dp: _p, src: _s, ...rest } = want;
      want = rest;
    }
    if (want.k) this.kPref = want.k;
    const id = list.some((d) => d.id === want.ds) ? want.ds! : list[0]?.id;
    if (!id) { this.failed = "the server has no datasets"; return; }
    await this.openDataset(id, want);
  }

  /** Opens a dataset: closes the old socket, drops everything of the old dataset (late REST answers are
   *  ignored), connects, loads the detector / overlay / first layer and restores a selection from `want`. */
  async openDataset(id: string, want: ViewHash = {}): Promise<void> {
    const ds = this.datasets.find((d) => d.id === id);
    if (!ds) return;
    const gen = ++this.gen;
    this.socket?.close();
    this.socket = null;
    this.abort?.abort();
    const abort = (this.abort = new AbortController()), signal = abort.signal;
    this.layers.clear();
    this.layerFetch.clear();

    this.ds = ds;
    this.layerList = [...ds.layers];
    this.layerId = null;
    this.mapImage = null;
    this.mapLayer = null;
    if (!ds.layers.length) this.showBlank();
    this.disp = {};
    this.loadingLayer = null;
    this.sel = null;
    this.locked = false;
    this.roiDrag = null;
    this.roiMove = false;
    this.hoverRS = null;
    this.rsReadout = "";
    this.dp = null;
    this.info = null;
    this.pacbed = null;
    this.mask = null;
    this.dpReadout = "";
    this.staticPrims = [];
    this.hoverKey = null;
    this.error = null;
    this.virt = this.live = this.auto = this.rotationFit = this.cal = null;
    this.quantity = "sum";
    this.com = { descan: true, highpass: 0, pose: 0 };
    this.livePrev = this.keeping = null;
    this.previewT.clear();
    this.vdProg = "";
    this.vdProgress = null;
    this.vdDrag = null;
    this.dpSource = "all";
    this.dpFixed = this.pick = this.segment = null;
    this.parts = [];
    this.sign = 1;
    if (this.mode === "range") this.mode = "point";
    this.m.reset();
    this.kUnit = defaultUnit(ds.calib, want.k ?? this.kPref);
    this.groups = Object.fromEntries((ds.overlay_groups ?? []).map((g) =>
      [g.id, g.id in this.groupPref ? this.groupPref[g.id] : g.visible !== false]));
    this.setTool("none");
    this.status = { state: "connecting" };

    this.socket = this.deps.createSocket(ds, {
      status: (s) => { if (gen === this.gen) this.onStatus(s); },
      dp: (f) => { if (gen === this.gen) this.onDp(f); },
      virtual: (f) => { if (gen === this.gen) this.onVirtual(f); },
      kept: (h) => { if (gen === this.gen) this.onKept(h); },
      calib: (h) => { if (gen === this.gen) this.onCalib(h.calib); },
      error: (e) => { if (gen === this.gen) this.onError(e); },
    });

    // the selection of the URL: its DP request goes out as soon as the socket is live
    if (want.y !== undefined && want.x !== undefined) {
      const [H, W] = ds.shape;
      const h = clamp(want.h || 1, 1, H), w = clamp(want.w || 1, 1, W);
      const y0 = clamp(want.y, 0, H - h), x0 = clamp(want.x, 0, W - w);
      if (h * w > 1) this.setMode("roi");
      this.locked = true;
      this.setSel({ y0, x0, y1: y0 + h, x1: x0 + w });
    }

    this.restore(want);
    const first = want.layer && this.layerList.some((l) => l.id === want.layer) ? want.layer : this.layerList[0]?.id;
    const detector = this.deps.fetchDetector(ds.id, ds.sig, signal).then(
      (d) => {
        if (gen !== this.gen) return;
        this.mask = d.mask;
        this.pacbed = { image: { data: d.pacbed, width: ds.sig[1], height: ds.sig[0] }, hist: d.hist, hdr: null };
        this.auto = { frames: d.frames, fit: d.fit, detectors: d.detectors };
        if (this.dpSource === "pacbed" || !(this.sel || this.pick?.rect) || (this.dpSource !== "max" && !this.dp?.hdr)) this.showPacbed();
        if (this.det && !this.parts.length) this.tool = this.presetOf(this.det) ?? this.tool;       // restored from a URL
        this.firstMap();
      },
      (e) => { if (gen === this.gen && !isAbort(e)) this.fail("detector", e); });
    const overlay = this.deps.fetchOverlay(ds.id, signal).then(
      (p) => { if (gen === this.gen) this.staticPrims = Array.isArray(p) ? p : []; },
      (e) => { if (gen === this.gen && !isAbort(e)) console.warn("static overlay unavailable:", e); });
    const layer = first ? this.selectLayer(first) : (this.updateHash(), Promise.resolve());
    await Promise.all([detector, overlay, layer]);
  }

  /** What a URL says beyond layer and selection. The map on top is the layer, if the URL names one. */
  private restore(want: ViewHash): void {
    if (want.src && this.sources.some((s) => s.value === want.src)) this.setSource(want.src);
    if (want.dp) {
      const [scale, cmap, lo, hi, fixed] = want.dp;
      this.dpScale = scale;
      this.dpCmap = cmap;
      if (fixed) this.dpFixed = { vmin: lo, vmax: hi }; else { this.minPct = lo; this.maxPct = hi; }
    }
    if (want.layer && want.map && this.layerList.some((l) => l.id === want.layer))
      this.disp[want.layer] = { cmap: want.map[0], vmin: want.map[1], vmax: want.map[2] };
    const q = want.com?.maps[0];
    if (q) {
      this.quantity = q;
      const { descan = true, highpass = 0, pose = 0 } = want.com!;
      this.com = { descan, highpass, pose };
    }
    let det = want.det;
    if (det?.kind === "combine") {
      this.parts = det.parts.slice(0, -1);
      this.sign = det.parts.at(-1)!.weight;
      det = det.parts.at(-1)!.det;
    }
    if (det) {
      this.tool = (!this.parts.length && this.presetOf(det)) || (det.kind === "spots" ? "none" : det.kind);
      this.det = withDetectorDefaults(det, this.centre);
      if (det.kind === "ring" && det.a1 != null) this.segment = { a0: det.a0 ?? 0, a1: det.a1 };
    }
    if (!q && !det) return;
    this.compute();
    if (want.layer && this.virt) this.virt = { ...this.virt, shown: true };
  }

  /** The ready-made detector that is exactly this one, as a tool. */
  private presetOf(det: Detector): Tool | null {
    const same = (d: Detector) => JSON.stringify(withDetectorDefaults(d, this.centre), figures) === JSON.stringify(det, figures);
    const i = this.presets.findIndex((p) => same(p.det));
    return i < 0 ? null : `preset:${i}`;
  }

  /** A dataset without maps gets one: the bright-field image, or the total intensity. */
  private firstMap(): void {
    if (this.layerList.length || this.tool !== "none" || this.quantity !== "sum" || this.live || this.virt || this.cal ||
      !this.auto?.detectors.length) return;
    this.setTool(`preset:${this.ds!.detectors.length}`);
  }

  /** A reconnect clears errors; the image on screen is computed again (from the disk cache, normally), since only
   *  the connection that asked for it can keep it. */
  private onStatus(s: SocketStatus): void {
    this.status = s;
    this.error = null;
    if (s.state === "live" && s.server?.calib) this.onCalib(s.server.calib);      // it may have changed meanwhile
    if (s.state !== "live") {
      this.keeping = null;
      if (this.live) this.live = { ...this.live, rid: null };
    } else if (this.live?.rid === null && !this.virt) this.recompute(this.liveOf);
  }

  private fail(what: string, e: unknown) {
    console.error(`${what}:`, e);
    this.error = `${what}: ${errText(e)}`;
  }

  destroy(): void {
    this.gen++;
    this.socket?.close();
    this.socket = null;
    this.abort?.abort();
  }

  // ================================================================ layers

  private fetchLayer(lid: string): Promise<MapImage> {
    const hit = this.layerFetch.get(lid);
    if (hit) return hit;
    const ds = this.ds!, cache = this.layers, inflight = this.layerFetch;
    const p = this.deps.fetchLayer(ds.id, lid, this.abort?.signal).then(
      (L) => { cache.set(lid, L); inflight.delete(lid); return L; },
      (e) => { inflight.delete(lid); throw e; });
    inflight.set(lid, p);
    return p;
  }

  /** No map: an empty one of the scan's shape, so that hovering shows diffraction patterns at once. */
  private showBlank(): void {
    const [height, width] = this.ds!.shape;
    this.layerId = this.mapLayer = null;
    this.mapImage = { data: new Float32Array(height * width), width, height, range: [0, 1] };
  }

  /** Removes a kept virtual image, here and on the server. */
  dropLayer(lid: string): void {
    if (this.status.state !== "live" || this.layerList.find((l) => l.id === lid)?.group !== VIRTUAL_GROUP) return;
    this.socket?.drop(lid);
    this.forget(lid);
  }

  /** Takes a layer off the lists; if it is shown, another map takes its place. */
  private forget(lid: string): void {
    const at = this.ds!.layers.findIndex((l) => l.id === lid);
    if (at >= 0) this.ds!.layers.splice(at, 1);
    this.layerList = this.layerList.filter((l) => l.id !== lid);
    this.layers.delete(lid);
    delete this.disp[lid];
    if (this.layerId === lid || this.mapLayer === lid) this.showOther(null);
  }

  /** The map shown is gone: `prev` if it still exists, else the first one, else the empty map. */
  private showOther(prev: string | null): void {
    const back = prev && this.layerList.some((l) => l.id === prev) ? prev : this.layerList[0]?.id;
    this.showBlank();
    if (back) void this.selectLayer(back);
  }

  /** Shows a layer (fetched once per dataset); `layer.switch` is recorded for cached layers. */
  async selectLayer(lid: string): Promise<void> {
    const t0 = performance.now(), gen = this.gen;
    this.layerId = lid;
    if (lid === VIRTUAL_LIVE && !this.layers.has(lid)) return;    // no frame yet: the first one will be shown
    let L = this.layers.get(lid);
    const cached = !!L;
    if (!L) {                                                     // the previous map stays shown while loading
      this.loadingLayer = lid;
      try {
        L = await this.fetchLayer(lid);
      } catch (e) {
        if (gen === this.gen && !isAbort(e)) {
          this.fail(`layer ${lid}`, e);
          if (this.layerId === lid) this.layerId = this.mapLayer;  // the select shows what is drawn
          if (!this.mapImage) this.showBlank();                   // still something to hover
          if (this.layerList.find((l) => l.id === lid)?.group === VIRTUAL_GROUP) {      // removed in another window
            this.forget(lid);
            this.firstMap();
          }
        }
        return;
      } finally {
        if (gen === this.gen && this.loadingLayer === lid) this.loadingLayer = null;
      }
      if (gen !== this.gen || this.layerId !== lid) return;      // another dataset / layer meanwhile
    }
    if (!this.disp[lid]) this.disp[lid] = defaultDisp(this.layerList.find((l) => l.id === lid), L.range);
    this.mapImage = L;
    this.mapLayer = lid;
    if (cached) {
      this.drawNow("map");
      perf.record("layer.switch", performance.now() - t0);
    }
    this.repick();
    this.updateHash();
  }

  /** Changes the current layer's display (cmap / vmin / vmax); `display.update` recorded. */
  setLayerDisp(patch: Partial<LayerDisp>, done = true): void {
    const lid = this.mapLayer;
    if (!lid || !this.disp[lid]) return;
    const t0 = performance.now();
    Object.assign(this.disp[lid], patch);
    this.drawNow("map");
    perf.record("display.update", performance.now() - t0);
    if (done) this.updateHash();
  }

  /** Auto contrast: the server's 0.5-99.5 % range of the layer (symmetric for symmetric layers). */
  autoRange(): void {
    const L = this.mapImage;
    if (!L || !this.mapLayer) return;
    const d = defaultDisp(this.layerMeta, L.range);
    this.setLayerDisp({ vmin: d.vmin, vmax: d.vmax });
  }

  // ================================================================ selection

  setMode(m: Mode): void {
    const was = this.mode;
    this.mode = m;
    if (m !== "roi") this.roiDrag = null;
    if (m !== "point" && this.m.profile === "map") this.m.profile = "off";
    if (m === "range") { this.unlock(); this.sel = null; this.repick(); }
    else if (was === "range") { this.pick = null; this.socket?.cancelDp(); this.showPacbed(); }
    this.syncRoiInputs();
  }

  setSel(sel: Rect): void {
    const same = sameRect(this.sel, sel);
    this.sel = sel;
    this.syncRoiInputs();
    if (this.locked) this.updateHash();
    if (!same) this.requestDP();
    else this.prefetchNeighbours();
  }

  /** Mode "range": the positions with lo <= value <= hi on the map shown. */
  setPick(lo: number, hi: number): void {
    const L = this.mapImage, layer = this.mapLayer;
    if (!L || !layer || !this.ds) return;
    if (hi < lo) [lo, hi] = [hi, lo];
    const { on, n, rect } = within(L, lo, hi);
    this.pick = { lo, hi, layer, of: this.mapKind(), on, n, rect, mask: rect ? packBits(on, L.width, rect) : "" };
    if (rect) this.requestDP(); else { this.socket?.cancelDp(); this.showPacbed(); }
  }

  /** What the map shows, for its limits: a layer, or the quantity of the live map. */
  private mapKind(): string {
    const q = this.live?.com?.maps[0];
    return this.mapLayer !== VIRTUAL_LIVE ? this.mapName : q ? (/com$/.test(q) ? q : `CoM ${q}`) : "virtual image";
  }

  /** Another map, or new values on it: its upper 5 % to start with, the same limits if it is the same map. */
  private repick(): void {
    if (this.mode !== "range" || !this.mapImage || !this.mapLayer) return;
    const h = this.m.mapHist!, p = this.pick;
    if (p?.layer === this.mapLayer && p.of === this.mapKind()) this.setPick(p.lo, p.hi);
    else this.setPick(percentile(h, 95), h.hi);
  }

  private syncRoiInputs(): void {
    const s = this.sel;
    if (!s || this.mode !== "roi") return;
    this.roi.y0 = s.y0;
    this.roi.x0 = s.x0;
    if (area(s) > 1) { this.roi.h = s.y1 - s.y0; this.roi.w = s.x1 - s.x0; }
  }

  private roiSize(): [number, number] {
    const [H, W] = this.ds!.shape;
    return [clamp(Math.round(+this.roi.h) || 1, 1, H), clamp(Math.round(+this.roi.w) || 1, 1, W)];
  }

  /** The fixed-size ROI centred on scan pixel q, kept inside the grid. */
  roiAt(q: Pix): Rect {
    const [H, W] = this.ds!.shape, [h, w] = this.roiSize();
    const y0 = clamp(q.y - Math.floor(h / 2), 0, H - h), x0 = clamp(q.x - Math.floor(w / 2), 0, W - w);
    return { y0, x0, y1: y0 + h, x1: x0 + w };
  }

  get fixedRoi(): boolean { return this.mode === "roi" && this.roiFixed; }

  /** y0 / x0 / h / w typed: lock that ROI. */
  roiFromInputs(): void {
    if (!this.ds) return;
    const [H, W] = this.ds.shape, [h, w] = this.roiSize();
    const y0 = clamp(Math.round(+this.roi.y0) || 0, 0, H - h), x0 = clamp(Math.round(+this.roi.x0) || 0, 0, W - w);
    this.locked = true;
    this.setSel({ y0, x0, y1: y0 + h, x1: x0 + w });
    this.syncRoiInputs();
  }

  setRoiFixed(on: boolean): void {
    this.roiFixed = on;
    if (this.fixedRoi && this.hoverRS && !this.locked) this.setSel(this.roiAt(this.hoverRS));
  }

  /** Arrow keys: move the selection by (dy, dx) and lock it. */
  move(dy: number, dx: number): void {
    const s = this.sel;
    if (!s || !this.ds) return;
    const [H, W] = this.ds.shape, h = s.y1 - s.y0, w = s.x1 - s.x0;
    const y0 = clamp(s.y0 + dy, 0, H - h), x0 = clamp(s.x0 + dx, 0, W - w);
    this.locked = true;
    this.setSel({ y0, x0, y1: y0 + h, x1: x0 + w });
  }

  unlock(): void {
    if (!this.locked) return;
    this.locked = false;
    this.socket?.prefetch([]);
    this.updateHash();
  }

  // ---------------------------------------------------------------- map pointer

  rsHover(p: PointerPos | null): void {
    if (this.m.fft) { this.rsReadout = this.m.specReadout(p); return; }
    if (!p) return this.rsLeave();
    this.hoverT = performance.now();
    const q = pix(p);
    this.hoverRS = q;
    const L = this.mapImage;
    if (!p.inside || !L || !this.ds) { this.rsReadout = ""; return; }
    if (this.fixedRoi && !this.locked) this.setSel(this.roiAt(q));
    const v = L.data[q.y * L.width + q.x], g = this.ds.grid;
    this.rsReadout = `(y ${q.y}, x ${q.x})  pose0 scan (${q.y + g[0]}, ${q.x + g[2]})` +
      (this.mapLayer ? `   ${this.mapName}: ${fmt(v)}` + (this.mapUnit ? ` ${this.mapUnit}` : "") : "");
    if (this.mode === "point" && !this.locked) this.setSel({ y0: q.y, x0: q.x, y1: q.y + 1, x1: q.x + 1 });
  }

  /** The pointer left the map: unlocked point / fixed-ROI selections go back to the PACBED. */
  rsLeave(): void {
    this.hoverRS = null;
    this.rsReadout = "";
    if (!this.locked && (this.mode === "point" || this.fixedRoi) && this.sel) {
      this.sel = null;
      this.socket?.cancelDp();
      this.showPacbed();
    }
  }

  rsClick(p: PointerPos): void {
    this.roiMove = false;
    this.roiDrag = null;
    this.m.up();
    if (!p.inside || !this.mapImage || this.m.fft) return;
    const q = pix(p), s = this.sel;
    if (this.fixedRoi) {                                   // click = lock here / unlock inside the locked ROI
      if (this.locked && s && q.y >= s.y0 && q.y < s.y1 && q.x >= s.x0 && q.x < s.x1) { this.unlock(); return; }
      this.locked = true;
      this.setSel(this.roiAt(q));
      return;
    }
    if (this.mode !== "point") return;
    if (this.locked && s && s.y0 === q.y && s.x0 === q.x) { this.unlock(); return; }
    this.locked = true;
    this.setSel({ y0: q.y, x0: q.x, y1: q.y + 1, x1: q.x + 1 });
  }

  rsDown(p: PointerPos): void {
    if (this.m.fft) return;
    if (this.m.profile === "map") { this.m.down("map", p); return; }
    if (this.mode !== "roi" || !this.mapImage) return;
    if (this.roiFixed) this.roiMove = true;               // move the fixed-size ROI with the pointer
    else this.roiDrag = { a: pix(p), b: pix(p) };
  }

  rsMove(p: PointerPos): void {
    if (this.m.profile === "map") { this.m.move("map", p); return; }
    if (this.mode !== "roi") return;
    if (this.roiMove) { this.locked = true; this.setSel(this.roiAt(pix(p))); }
    else if (this.roiDrag) this.roiDrag = { a: this.roiDrag.a, b: pix(p) };
  }

  rsUp(p: PointerPos): void {
    if (this.m.profile === "map") { this.m.move("map", p); this.m.up(); return; }
    if (this.roiMove) { this.roiMove = false; return; }
    if (this.mode !== "roi" || !this.roiDrag || !this.ds) return;
    const { a } = this.roiDrag, b = pix(p), [H, W] = this.ds.shape;
    this.roiDrag = null;
    this.locked = true;
    this.setSel({
      y0: clamp(Math.min(a.y, b.y), 0, H - 1), x0: clamp(Math.min(a.x, b.x), 0, W - 1),
      y1: clamp(Math.max(a.y, b.y) + 1, 1, H), x1: clamp(Math.max(a.x, b.x) + 1, 1, W),
    });
  }

  // ================================================================ DP requests

  private query(r: Rect): DpQuery {
    const src = this.dpSource, q: DpQuery = { rect: { y0: r.y0, y1: r.y1, x0: r.x0, x1: r.x1 }, poses: /^p\d/.test(src) ? [+src.slice(1)] : null, inpaint: this.inpaint };
    if (src === "max") q.reduce = "max";
    return q;
  }

  requestDP(): void {
    if (this.dpSource === "pacbed") { this.showPacbed(); return; }
    if (this.mode === "range" && this.pick?.rect) {
      this.socket?.requestDp({ ...this.query(this.pick.rect), mask: this.pick.mask });
      return;
    }
    if (!this.sel) return;
    const t = performance.now();
    this.reqLag = this.hoverT && t - this.hoverT < 50 ? t - this.hoverT : 0;
    this.hoverT = 0;
    this.socket?.requestDp(this.query(this.sel));
    this.prefetchNeighbours();
  }

  /** Prefetch the arrow-key neighbours of a locked selection (into the socket's cache). */
  private prefetchNeighbours(): void {
    if (!this.socket || !this.ds) return;
    if (!this.locked || !this.sel || this.dpSource === "pacbed") { this.socket.prefetch([]); return; }
    this.socket.prefetch(neighbours(this.sel, this.ds.shape).map((r) => this.query(r)));
  }

  /** The pattern of the whole scan: the mean, or the maximum of its frames. */
  showPacbed(): void {
    if (this.dpSource === "max" && this.ds) {
      this.socket?.requestDp(this.query({ y0: 0, y1: this.ds.shape[0], x0: 0, x1: this.ds.shape[1] }));
      return;
    }
    if (!this.pacbed) return;
    this.dp = this.info = this.pacbed;
  }

  setSource(src: string): void {
    this.dpSource = src;
    this.updateHash();
    if ((this.sel || this.pick?.rect) && src !== "pacbed") this.requestDP();
    else { this.socket?.cancelDp(); this.socket?.prefetch([]); this.showPacbed(); }
  }

  setInpaint(on: boolean): void {
    this.inpaint = on;
    this.requestDP();
    if (this.live || this.virt) this.recompute(this.liveOf);
  }

  private onDp(f: DpFrame): void {
    if (this.dpSource === "pacbed") return;
    const [sy, sx] = this.sig;
    this.error = null;
    const mask = f.query?.mask, pick = mask && this.pick?.mask === mask ? this.pick : null;
    const shown: ShownDp = { image: { data: f.image, width: sx, height: sy }, hist: f.hist, hdr: f.hdr, query: f.query, pick };
    this.dp = shown;
    this.drawNow("dp");                                    // the DP (and its overlay) first ...
    perf.record("dp.client", this.reqLag + (performance.now() - f.timing.received));
    this.reqLag = 0;
    this.info = shown;                                     // ... the info panel follows before the next paint
  }

  /** DP display (scale / cmap / min % / max %); `display.update` recorded. */
  setDpDisplay(patch: { scale?: Scale; cmap?: string; minPct?: number; maxPct?: number; fixed?: { vmin: number; vmax: number } | null }, done = true): void {
    const t0 = performance.now();
    if (patch.fixed !== undefined) this.dpFixed = patch.fixed;
    if (patch.minPct != null || patch.maxPct != null) this.dpFixed = null;
    if (patch.scale) this.dpScale = patch.scale;
    if (patch.cmap) this.dpCmap = patch.cmap;
    if (patch.minPct != null) this.minPct = patch.minPct;
    if (patch.maxPct != null) this.maxPct = patch.maxPct;
    this.drawNow("dp");
    perf.record("display.update", performance.now() - t0);
    if (done) this.updateHash();
  }

  // ---------------------------------------------------------------- DP pointer, keys

  dpHover(p: PointerPos | null): void {
    const dp = this.m.shown, c = this.ds?.calib;
    if (!p || !p.inside || !dp || !c) { this.dpReadout = ""; this.setHoverKey(null); return; }
    const q = pix(p), v = dp.image.data[q.y * dp.image.width + q.x], [cy, cx] = c.centre, K = this.k;
    const kx = (p.x - 0.5 - cx) * K.f, ky = (p.y - 0.5 - cy) * K.f;      // continuous k at the cursor
    const kr = Math.hypot(kx, ky), phi = (Math.atan2(ky, kx) * 180) / Math.PI;
    let s = `k (${kfmt(kx, K.d)}, ${kfmt(ky, K.d)}) ${K.u}  |k| ${kr.toFixed(K.d)} ${K.u}  φ ${phi.toFixed(0)}°  ` + (c.inv_nm_per_px ? `${spacing((kr / K.f) * c.inv_nm_per_px)}  ` : "") +
      `det (${q.y}, ${q.x})  I ${fmt(v)}`;
    const vi = this.views.dp?.viewInfo();
    const key = vi ? keyAt(this.prims, p, vi, this.visible) : null;
    if (key != null) s += `   ${this.keyLabel(key)} ${key}`;
    this.dpReadout = s;
    this.setHoverKey(key);
  }

  visible = (group: string): boolean => this.groups[group] !== false;

  keyLabel(key: Key): string {
    for (const t of this.tables)
      if (t.kind === "table" && t.key_label && t.rows.some((r) => sameKey(r.key, key))) return t.key_label;
    return "key";
  }

  setHoverKey(k: Key | null): void {
    if (k == null ? this.hoverKey == null : sameKey(k, this.hoverKey)) return;
    this.hoverKey = k;
  }

  setGroup(id: string, on: boolean): void {
    this.groups[id] = on;
    this.groupPref[id] = on;
  }

  setKUnit(u: KUnit): void {
    this.kUnit = u;
    this.kPref = u;
    this.updateHash();
  }

  // ================================================================ virtual detector

  /** Picks a detector; one that is complete at once (ring default, preset) is computed right away. */
  setTool(t: Tool): void {
    this.cal = null;
    this.dropped = null;
    if (t === "none") { this.parts = []; this.sign = 1; }
    else if (this.m.profile === "dp") this.m.profile = "off";
    this.tool = t;
    this.vdDrag = null;
    const preset = t.startsWith("preset:") ? this.presets[+t.slice(7)] : null;
    if (t === "none" || !this.ds) this.det = null;
    else if (preset) this.det = withDetectorDefaults(preset.det, this.centre);
    else if (t === "ring") {                               // default ring 80-110 px on a 512 detector, scaled
      const m = Math.min(this.sig[0], this.sig[1]), [cy, cx] = this.centre;
      this.det = { kind: "ring", cy, cx, r0: Math.round((m * 5) / 32), r1: Math.round((m * 55) / 256), ...this.segment };
    } else this.det = null;
    this.compute();
  }

  presetText(i: number): string {
    const p = this.presets[i];
    return p && this.ds ? detectorText(withDetectorDefaults(p.det, this.centre), this.ds.calib, this.kUnit) : "";
  }

  /** Sum or CoM map of the chosen detector; without one, CoM takes a little more than the bright-field disk. */
  setQuantity(q: Quantity): void {
    // a ready-made detector on the bright-field disk ends at its edge, where the signal of the CoM is
    if (this.quantity === "sum" && this.preset && this.auto?.detectors.includes(this.preset)) {
      this.dropped = this.tool;
      this.tool = "none";
      this.det = null;
    }
    this.quantity = q;
    if (q === "sum" && this.tool === "none" && this.dropped) { this.setTool(this.dropped); return; }
    this.compute();
  }

  /** What the tool and the quantity stand for, null while there is nothing to compute. */
  private request(change: Partial<ComRequest> = {}): Detector[] | ComRequest | null {
    if (this.quantity === "sum") return this.whole && [this.whole];
    return { maps: [this.quantity], region: $state.snapshot(this.det) as Detector | null, ...this.com, ...change };
  }

  /** Keeps the shape drawn and starts another one that is added (1) or subtracted (-1). */
  addPart(sign: 1 | -1): void {
    if (this.det && this.det.kind !== "combine") this.parts = [...this.parts, { det: this.det, weight: this.sign }];
    if (!this.parts.length) return;
    this.sign = sign;
    this.det = null;
    if (this.tool.startsWith("preset:")) this.tool = "disk";
  }

  removePart(i: number): void {
    this.parts = this.parts.filter((_, j) => j !== i);
    if (!this.parts.length) this.sign = 1;
    if (this.whole) this.compute(); else this.setTool("none");
  }

  /** The ring from angle a0 to a1 only (degrees from kx towards ky); the whole circle: null. */
  setSegment(s: { a0: number; a1: number } | null): void {
    this.segment = s && s.a1 - s.a0 < 360 ? s : null;
    if (this.det?.kind !== "ring") return;
    if (this.preset) this.tool = "ring";                    // a changed preset is a ring of its own
    const { a0: _a, a1: _b, ...ring } = this.det;
    this.det = { ...ring, ...this.segment };
    this.compute();
  }

  /** The inner or outer radius of the ring, from a mark on the radial profile. */
  setRadius(i: number, r: number, done: boolean): void {
    const d = this.det;
    if (d?.kind !== "ring") return;
    if (this.preset) this.tool = "ring";
    this.det = i ? { ...d, r1: Math.max(r, (d.r0 ?? 0) + 0.5) } : { ...d, r0: Math.min(Math.max(0, r), d.r1 - 0.5) };
    if (done) this.compute(); else this.preview();
  }

  /** CoM options. `done` false: a slider still moves (previews need no new data once a map was computed). */
  setCom(patch: Partial<Viewer["com"]>, done = true): void {
    Object.assign(this.com, patch);
    if (done) this.compute(); else this.preview();
  }

  /** Rotation / flip from detector to scan axes: a part of the calibration. */
  setRotation(values: Pick<CalibValues, "rotation_deg" | "flip">, done = true): void {
    if (done) this.setCalib(values);
    else this.preview(values);
  }

  setCalib(values: CalibValues): void { this.socket?.setCalib(values); }

  turned = (deg: number, by = 180): number => turned(deg, by);

  /** Takes over the fitted rotation (`turn`: 180 to swap the sign of the potential). */
  useFit(turn = 0): void {
    const f = this.rotationFit;
    if (f?.ok) this.setRotation({ rotation_deg: turned(f.rotation_deg, turn), ...(f.flip === null ? {} : { flip: f.flip }) });
  }

  openCalib(on: boolean): void {
    if (on && this.tool !== "none") this.setTool("none");
    this.cal = on && this.ds ? new CalibTool(this.ds.calib, this.auto?.fit, this.sig) : null;
  }

  applyCalib(): void {
    if (this.cal) this.setCalib(this.cal.values());
  }

  /** The server's calibration changed: units, the ring's centre and the CoM on screen follow. */
  private onCalib(calib: Calib): void {
    const ds = this.ds!, had = this.units.length;
    if (JSON.stringify(calib) === JSON.stringify(ds.calib)) return;
    this.error = null;
    this.ds = { ...ds, calib };
    this.datasets = this.datasets.map((d) => (d === ds ? this.ds! : d));
    if (this.units.length > had || !(this.units as string[]).includes(this.kUnit)) this.kUnit = defaultUnit(calib, this.kPref);
    const [y, x] = ds.calib.centre, [cy, cx] = calib.centre, moved = <D extends Detector>(d: D): D =>       // rings around the centre
      (d.kind === "ring" && d.cy === y && d.cx === x ? { ...d, cy, cx } : d);
    if (this.det && !this.preset) this.det = moved(this.det);
    this.parts = this.parts.map((p) => ({ ...p, det: moved(p.det) }));
    if (this.quantity === "sum" && (!this.whole || JSON.stringify([this.whole]) === JSON.stringify(this.liveOf))) return;
    this.recompute();
  }

  /** compute() for a reason other than a new detector: another map that is looked at stays. */
  private recompute(what?: Detector[] | ComRequest | null): void {
    const aside = this.live != null && this.layerId !== VIRTUAL_LIVE;
    this.compute(what);
    if (aside && this.virt) this.virt = { ...this.virt, shown: true };
  }

  vdDown(p: PointerPos): void {
    if (this.cal) { this.cal.down(p.y - 0.5, p.x - 0.5, this.views.dp?.viewInfo().px(8) ?? 0); return; }
    if (this.m.profile === "dp") { this.m.down("dp", p); return; }
    const t = this.tool;
    if (t === "none" || t.startsWith("preset:")) return;
    const [cy, cx] = this.centre;
    this.vdDrag = t === "ring" ? { r: Math.hypot(p.y - cy - 0.5, p.x - cx - 0.5) } : { p };
    this.dpReadout = "";                                   // the readout line shows the detector while dragging
  }

  vdMove(p: PointerPos): void {
    if (this.cal) { this.cal.move(p.y - 0.5, p.x - 0.5); return; }
    if (this.m.profile === "dp") { this.m.move("dp", p); return; }
    const t = this.tool, d = this.vdDrag;
    if (!d) return;
    const [cy, cx] = this.centre;
    if (t === "ring" && d.r != null) {
      const r = Math.hypot(p.y - cy - 0.5, p.x - cx - 0.5);
      this.det = { kind: "ring", cy, cx, r0: Math.min(r, d.r), r1: Math.max(r, d.r), ...this.segment };
    } else if (t === "disk" && d.p) {
      this.det = { kind: "disk", cy: d.p.y - 0.5, cx: d.p.x - 0.5, r1: Math.hypot(p.y - d.p.y, p.x - d.p.x) };
    } else if (t === "rect" && d.p) {
      this.det = {
        kind: "rect", y0: Math.round(Math.min(p.y, d.p.y)), y1: Math.round(Math.max(p.y, d.p.y)),
        x0: Math.round(Math.min(p.x, d.p.x)), x1: Math.round(Math.max(p.x, d.p.x)),
      };
    }
    d.moved = true;
    this.preview();
  }

  /** The end of a drag (p) or of a click (null: nothing changed): the exact image follows the last preview. */
  vdUp(p: PointerPos | null): void {
    if (p) this.vdMove(p);
    this.cal?.up();
    this.m.up();
    const moved = this.vdDrag?.moved;
    this.vdDrag = null;
    if (moved) this.compute();
  }

  /** Computes the image of the detector or the CoM map (a new job cancels the running one). */
  compute(what?: Detector[] | ComRequest | null): void {
    this.updateHash();
    what ??= this.request();
    if (!what || !this.socket) return;
    const kind = (w: Detector[] | ComRequest | null) => (Array.isArray(w) ? "sum" : w?.maps[0]);
    const over = this.live?.state === "preview" && kind(this.liveOf) === kind(what);
    this.liveOf = what;
    this.startVirtual(this.socket.requestVirtual(what, this.inpaint), false, over);
    this.vdProg = "starting…";
    this.vdProgress = 0;
  }

  /** The CoM sums of this request are in the server's memory: every other map of them is instant. */
  private known(what: ComRequest): boolean {
    const of = this.liveOf;
    return !!this.live && this.live.state !== "partial" && (!this.virt || this.virt.preview) && !!of && !Array.isArray(of) && of.pose === what.pose &&
      JSON.stringify(of.region) === JSON.stringify(what.region);
  }

  /** A coarse image while something is dragged, if the data can deliver it. */
  private preview(change: Partial<ComRequest> = {}): void {
    const what = this.request(change);
    if (!what || !this.socket || !(this.ds?.preview || (!Array.isArray(what) && this.known(what)))) return;
    const rid = this.socket.requestPreview(what, this.inpaint);
    this.liveOf = what;
    this.previewT.set(rid, performance.now());
    this.startVirtual(rid, true, false);
    this.vdProg = "";
    this.vdProgress = null;
  }

  private startVirtual(rid: number, preview: boolean, over: boolean): void {
    if (this.layerId !== VIRTUAL_LIVE) this.livePrev = this.layerId;
    this.virt = { rid, preview, over, shown: this.layerId === VIRTUAL_LIVE };
  }

  /** Makes the finished virtual image a map of its own (a session layer on the server). */
  keep(): void {
    const image = this.layers.get(VIRTUAL_LIVE);
    if (!this.canKeep || !image || !this.socket) return;
    this.keeping = { rid: this.socket.keep(this.live!.rid!), image, disp: { ...this.disp[VIRTUAL_LIVE] } };
  }

  private onKept(h: KeptHeader): void {
    const k = this.keeping, id = h.layers[0];
    if (!k || k.rid !== h.rid || !id || !this.ds) return;
    this.keeping = null;
    const info: LayerInfo = { id, name: h.names[0] ?? id, group: VIRTUAL_GROUP, ...pickDisplay(h.display?.[0] ?? COUNTS) };
    this.layerList = [...this.layerList, info];
    this.ds.layers.push(info);                             // stays listed after a dataset switch
    this.layers.set(id, k.image);
    this.disp[id] = k.disp;
    if (this.layers.get(VIRTUAL_LIVE) !== k.image) return; // another detector meanwhile: its image stays
    const shown = this.layerId === VIRTUAL_LIVE;
    if (shown && this.pick) this.pick = { ...this.pick, layer: id, of: info.name };        // the same values, now a layer
    this.dropLive();
    if (shown) void this.selectLayer(id);
  }

  private dropLive(): void {
    this.live = null;
    delete this.disp[VIRTUAL_LIVE];
    this.layers.delete(VIRTUAL_LIVE);
  }

  cancelVirtual(): void {
    if (!this.virt) return;
    this.socket?.cancelVirtual();
    this.endVirtual("cancelled");
  }

  /** The job is over without a result: back to the layer shown before. */
  private endVirtual(text: string): void {
    this.virt = null;
    this.vdProg = text;
    this.vdProgress = null;
    this.dropLive();
    if (this.layerId === VIRTUAL_LIVE || this.mapLayer === VIRTUAL_LIVE) this.showOther(this.livePrev);
  }

  private onVirtual(f: VirtualFrame & { hists?: Histogram[] }): void {
    const v = this.virt, hdr = f.hdr, preview = !!hdr.preview;
    if (!v || v.preview !== preview || (!preview && hdr.rid !== v.rid)) return;
    const [height, width] = hdr.shape, range = hdr.ranges[0] ?? [0, 1], old = this.layers.get(VIRTUAL_LIVE);
    this.error = null;
    let data = f.images[0];
    if (!hdr.final && v.over && old && old.data.length === data.length) {      // rows below `done` are still 0
      const done = data.subarray(0, hdr.done * width);
      data = old.data.slice();
      data.set(done);
    }
    const image: MapImage = { data, width, height, range, hist: hdr.final && !preview ? f.hists?.[0] ?? histogram(data) : undefined };
    this.layers.set(VIRTUAL_LIVE, image);                  // selectable while it is computed
    const display = hdr.display?.[0] ?? COUNTS, before = this.live?.display.cmap;
    this.live = { name: hdr.names?.[0] ?? "virtual image", state: preview ? "preview" : hdr.final ? "exact" : "partial", rid: hdr.rid,
                  display, com: hdr.com };
    if (hdr.final && hdr.com?.fit) this.rotationFit = hdr.com.fit;
    const d = defaultDisp(display, range), mine = before === display.cmap ? this.disp[VIRTUAL_LIVE]?.cmap : undefined;
    this.disp[VIRTUAL_LIVE] = { cmap: mine ?? d.cmap, vmin: d.vmin, vmax: d.vmax > d.vmin ? d.vmax : d.vmin + 1 };   // keeps a colormap picked by hand
    if (!v.shown || this.layerId === VIRTUAL_LIVE) {       // shown from the first frame on, unless left meanwhile
      const other = this.layerId !== VIRTUAL_LIVE;
      this.layerId = this.mapLayer = VIRTUAL_LIVE;
      this.mapImage = image;
      if (other) this.updateHash();                        // the URL names no layer now
    }
    if (preview) {
      this.drawNow("map");
      const t = this.previewT.get(hdr.rid);
      if (t !== undefined) perf.record("virtual.live", performance.now() - t);
      for (const rid of this.previewT.keys()) if (rid <= hdr.rid) this.previewT.delete(rid);
    } else if (!hdr.final) {
      this.vdProgress = Math.round((100 * hdr.done) / Math.max(1, hdr.total));
      this.vdProg = `${this.vdProgress} %`;
    } else {
      this.vdProgress = null;
      this.vdProg = `done in ${hdr.seconds} s`;
      if (this.mapLayer === VIRTUAL_LIVE) this.repick();
    }
    this.virt = hdr.final && (!preview || hdr.rid === v.rid) ? null : { ...v, shown: true };
  }

  private onError(e: ErrorHeader): void {
    console.error("server:", e.message);
    this.error = e.message;
    if (this.keeping && e.rid === this.keeping.rid) { this.keeping = null; return; }
    if (this.virt?.preview && this.live && this.live.state !== "partial") { this.virt = null; return; }     // the map stays
    if (this.virt && (e.rid === this.virt.rid || e.rid == null || this.virt.preview)) this.endVirtual(`failed: ${e.message}`);
  }

  /** A pointer gesture was cancelled (e.g. the browser took the pointer): drop half-drawn drags. */
  cancelDrag(): void {
    this.roiDrag = null;
    this.vdUp(null);
  }

  // ================================================================ misc

  updateHash(): void {
    const ds = this.ds;
    if (!ds) return;
    const lid = this.layerId, meta = this.layerList.find((l) => l.id === lid);
    const v: ViewHash = { ds: ds.id, k: this.kUnit };
    if (lid && lid !== VIRTUAL_LIVE && meta?.group !== VIRTUAL_GROUP) v.layer = lid;   // session layers do not last
    if (this.dpSource !== "all") v.src = this.dpSource;
    const first = this.presets[ds.detectors.length], auto = !ds.layers.length && this.quantity === "sum" && !!first &&
      JSON.stringify(this.whole) === JSON.stringify(withDetectorDefaults(first.det, this.centre));
    if (this.whole && !auto) v.det = this.quantity === "sum" ? this.whole : this.det ?? undefined;       // (the first map comes by itself)
    if (this.quantity !== "sum") v.com = { maps: [this.quantity], ...this.com };
    const d = v.layer ? this.disp[v.layer] : undefined, L = v.layer ? this.layers.get(v.layer) : undefined, d0 = L && defaultDisp(meta, L.range);
    if (d && d0 && (d.cmap !== d0.cmap || d.vmin !== d0.vmin || d.vmax !== d0.vmax)) v.map = [d.cmap, d.vmin, d.vmax];
    const f = this.dpFixed, [lo, hi] = f ? [f.vmin, f.vmax] : [this.minPct, this.maxPct];
    if (f || this.dpScale !== DP.scale || this.dpCmap !== DP.cmap || lo !== DP.minPct || hi !== DP.maxPct) v.dp = [this.dpScale, this.dpCmap, lo, hi, !!f];
    const s = this.sel;
    if (this.locked && s) {
      v.y = s.y0; v.x = s.x0;
      if (area(s) > 1) { v.h = s.y1 - s.y0; v.w = s.x1 - s.x0; }
    }
    this.deps.writeHash(v);
  }

  /** Applies pending state to the view and draws it now (input -> on screen within the handler). */
  drawNow(view: ViewId): void {
    flushSync();
    this.views[view]?.flush();
  }

  fitViews(): void {
    this.views.map?.fit();
    this.views.dp?.fit();
  }

  /** ImageView onstats: the interval between frames drawn for a zoom / pan (`frame`). */
  onStats(view: ViewId, s: DrawStats): void {
    if (!s.transform) return;
    const now = performance.now(), dt = now - this.lastFrame[view];
    this.lastFrame[view] = now;
    if (dt < 100) perf.record("frame", dt);
  }
}
