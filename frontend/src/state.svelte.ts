// App state and interaction (port of the M2 client, src/stemview/static/app.js): datasets, the real-space map and
// its selection (point / ROI), the diffraction pattern and its overlays, the info panel and virtual images. The
// panels render this state and forward pointer events to the methods here; nothing in this module touches the
// DOM except through the view handles the panels register (`views`).
//
// Rules kept from M2: hover = live DP, click = lock / unlock, arrows move the lock (Shift x10), Esc unlocks; ROI
// mode drags a rectangle (or fixed size: the ROI follows the cursor); every DP request goes through the dataset's
// socket (latest wins, LRU cache); a dataset switch closes the socket first and drops late REST answers
// (generation counter + AbortController).

import { flushSync } from "svelte";
import type {
  Display, DpFrame, DpQuery, Histogram, ImageData2D, LayerImage, PointerPos, Scale, SocketHandlers, SocketStatus,
  VirtualFrame, ViewHash, ViewInfo,
} from "./lib/contracts";
import type { DatasetMeta, Detector, DetectorPreset, DpHeader, ErrorHeader, Key, KUnit, LayerInfo, Prim, Rect, Table } from "./lib/protocol";
import type { DrawStats } from "./lib/gl/renderer";
import type { PillState } from "./lib/ui/StatusPill.svelte";
import { keyAt, sameKey, withDetectorDefaults } from "./lib/overlay/draw";
import { availableUnits, defaultUnit, detectorText, fmt, kfmt, resolveK } from "./lib/units";
import { histogram, percentile } from "./lib/histogram";
import { perf } from "./lib/perf";

// ------------------------------------------------------------------ types

/** What the app needs of a DatasetSocket (lib/socket.ts). */
export interface SocketLike {
  requestDp(q: DpQuery): void;
  prefetch(qs: DpQuery[]): void;
  cancelDp(): void;
  requestVirtual(dets: Detector[], inpaint: boolean): number;
  cancelVirtual(): void;
  close(): void;
}

/** REST, socket and URL hash (lib/api.ts, lib/socket.ts, lib/hash.ts); tests inject fakes. */
export interface Deps {
  fetchDatasets(): Promise<DatasetMeta[]>;
  fetchLayer(ds: string, layer: string, signal?: AbortSignal): Promise<LayerImage>;
  fetchDetector(ds: string, sig: [number, number], signal?: AbortSignal):
    Promise<{ pacbed: Float32Array; mask: Uint8Array; hist: Histogram }>;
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
export type Mode = "point" | "roi";
export type Tool = string;                         // "none" | "ring" | "disk" | "rect" | "preset:<i>"
export interface MapImage extends ImageData2D { range: [number, number]; hist?: Histogram }
export interface LayerDisp { cmap: string; vmin: number; vmax: number }
/** The DP on screen: a frame (hdr) or the PACBED (hdr null). */
export interface ShownDp { image: ImageData2D; hist: Histogram; hdr: DpHeader | null }
interface Pix { y: number; x: number }

export const VIRTUAL_LIVE = "__virtual";        // layer id of a virtual image being computed
const VIRTUAL_GROUP = "virtual";

const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const pix = (p: { x: number; y: number }): Pix => ({ y: Math.floor(p.y), x: Math.floor(p.x) });
const area = (r: Rect) => (r.y1 - r.y0) * (r.x1 - r.x0);
const sameRect = (a: Rect | null, b: Rect | null) =>
  !!a && !!b && a.y0 === b.y0 && a.y1 === b.y1 && a.x0 === b.x0 && a.x1 === b.x1;
const isAbort = (e: unknown) => e instanceof DOMException && e.name === "AbortError";
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Layer display defaults: the server's 0.5-99.5 % range, symmetric about 0 for symmetric layers (M2). */
export function defaultDisp(meta: LayerInfo | undefined, range: [number, number]): LayerDisp {
  const cmap = meta?.cmap ?? "gray";
  let [lo, hi] = range;
  if (!Number.isFinite(lo)) lo = 0;
  if (!Number.isFinite(hi)) hi = lo + 1;
  if (meta?.symmetric) { const a = Math.max(Math.abs(lo), Math.abs(hi)); return { cmap, vmin: -a, vmax: a }; }
  return { cmap, vmin: lo, vmax: hi };
}

/** The DP display range from the histogram (M2 showDP): max % over the non-zero pixels, min % over all. */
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

  // diffraction
  dpSource = $state("all");                          // "all" | "p<k>" | "pacbed"
  inpaint = $state(true);
  dpScale = $state<Scale>("log");
  dpCmap = $state("inferno");
  minPct = $state(50);
  maxPct = $state(99.8);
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
  virt = $state.raw<{ rid: number; prev: string | null; shown: boolean } | null>(null);
  vdProg = $state("");
  vdProgress = $state<number | null>(null);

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
  private vdDrag: { r?: number; p?: PointerPos } | null = null;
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
  presets = $derived<DetectorPreset[]>(this.ds?.detectors ?? []);
  preset = $derived<DetectorPreset | null>(this.tool.startsWith("preset:") ? this.presets[+this.tool.slice(7)] ?? null : null);

  /** Static primitives + those of the shown DP's result. */
  prims = $derived<Prim[]>(this.dp?.hdr?.result?.prims?.length ? [...this.staticPrims, ...this.dp.hdr.result.prims] : this.staticPrims);
  tables = $derived<Table[]>(this.info?.hdr?.result?.tables ?? []);

  mapDisplay = $derived.by((): Display => {
    const d = this.mapLayer ? this.disp[this.mapLayer] : undefined;
    return d ? { cmap: d.cmap, vmin: d.vmin, vmax: d.vmax, scale: "linear" } : { cmap: "gray", vmin: 0, vmax: 1, scale: "linear" };
  });
  dpDisplay = $derived.by((): Display => {
    const h = this.dp?.hist;
    const r = h ? dpRange(h, this.minPct, this.maxPct) : { vmin: 0, vmax: 1 };
    return { cmap: this.dpCmap, scale: this.dpScale, ...r };
  });

  /** Metadata of the shown layer (mapLayer): readout, colorbar and display controls follow what is drawn. */
  layerMeta = $derived<LayerInfo | undefined>(this.layerList.find((l) => l.id === this.mapLayer));
  mapUnit = $derived(this.mapLayer === VIRTUAL_LIVE ? "counts" : this.layerMeta?.unit ?? "");

  dsSummary = $derived.by(() => {
    const ds = this.ds;
    if (!ds) return "";
    const c = ds.calib;
    return `scan ${ds.shape[0]}×${ds.shape[1]} · ${ds.n_poses} pose(s) · ` +
      (c.k_per_px ? `${c.k_per_px} ${c.k_unit}/px` : "k uncalibrated") + (c.ht_kv ? ` · ${c.ht_kv} kV` : "") +
      ` · centre (${c.centre.map((v) => v.toFixed(1)).join(", ")})`;
  });

  sources = $derived.by(() => {
    const n = this.ds?.n_poses ?? 1;
    const out = [{ value: "all", label: n > 1 ? `sum of ${n} poses (aligned)` : "frame" }];
    if (n > 1) for (let k = 0; k < n; k++) out.push({ value: `p${k}`, label: `pose ${k} only` });
    out.push({ value: "pacbed", label: "PACBED (whole scan)" });
    return out;
  });

  pill = $derived.by((): { state: PillState; message?: string } => {
    if (this.failed) return { state: "failed", message: this.failed };
    const s = this.status;
    if (this.error && s.state === "live") return { state: "error", message: this.error };
    return { state: s.state, message: s.message };
  });

  /** Virtual detector parameters in the k unit (M2 vdText; the preset's name is on its button). */
  vdText = $derived.by(() => {
    const d = this.det;
    if (!d || !this.ds) return this.tool !== "none" ? "drag on the DP" : "";
    return detectorText(d, this.ds.calib, this.kUnit);
  });
  /** Detector and job status for the DP readout line (shown while the pointer is not reading k there). */
  vdLine = $derived.by(() => {
    const parts = [];
    if (this.tool !== "none") parts.push(`virtual detector${this.preset ? ` ${this.preset.name}` : ""}: ${this.vdText}`);
    if (this.vdProg) parts.push(this.vdProg);
    return parts.join(" · ");
  });

  /** Short job status for the toolbar ("42 %", "done", "failed", "cancelled"); the full text is in vdLine. */
  vdBadge = $derived(this.virt ? (this.vdProgress != null && this.vdProg !== "starting…" ? `${this.vdProgress} %` : "starting…")
    : this.vdProg.startsWith("done") ? "done" : this.vdProg.split(":")[0]);

  /** Info panel position lines (M2 renderInfo). */
  position = $derived.by((): { where: string; detail: string; merged: boolean } => {
    const dp = this.info;
    if (!dp) return { where: "hover the map", detail: "", merged: false };
    const hdr = dp.hdr;
    if (!hdr) return { where: "PACBED (whole scan)", detail: "", merged: false };
    const g = this.ds?.grid ?? [0, 0, 0, 0], a = area(hdr);
    const where = a === 1 ? `grid (y ${hdr.y0}, x ${hdr.x0}) · pose0 scan (${hdr.y0 + g[0]}, ${hdr.x0 + g[2]})`
      : `ROI y ${hdr.y0}–${hdr.y1 - 1}, x ${hdr.x0}–${hdr.x1 - 1} (${a} px)`;
    const detail = `${hdr.n} frames · ${Math.round(hdr.total)} counts · ${hdr.ms} ms`;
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
    const want = this.deps.readHash();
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
    this.virt = null;
    this.vdProg = "";
    this.vdProgress = null;
    this.vdDrag = null;
    this.dpSource = "all";
    this.kUnit = defaultUnit(ds.calib, want.k ?? this.kPref);
    this.groups = Object.fromEntries((ds.overlay_groups ?? []).map((g) =>
      [g.id, g.id in this.groupPref ? this.groupPref[g.id] : g.visible !== false]));
    this.setTool("none");
    this.status = { state: "connecting" };

    this.socket = this.deps.createSocket(ds, {
      status: (s) => { if (gen === this.gen) { this.status = s; this.error = null; } },   // a reconnect clears errors
      dp: (f) => { if (gen === this.gen) this.onDp(f); },
      virtual: (f) => { if (gen === this.gen) this.onVirtual(f); },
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

    const first = want.layer && this.layerList.some((l) => l.id === want.layer) ? want.layer : this.layerList[0]?.id;
    const detector = this.deps.fetchDetector(ds.id, ds.sig, signal).then(
      (d) => {
        if (gen !== this.gen) return;
        this.mask = d.mask;
        this.pacbed = { image: { data: d.pacbed, width: ds.sig[1], height: ds.sig[0] }, hist: d.hist, hdr: null };
        if (!this.dp || !this.dp.hdr || this.dpSource === "pacbed") this.showPacbed();
      },
      (e) => { if (gen === this.gen && !isAbort(e)) this.fail("detector", e); });
    const overlay = this.deps.fetchOverlay(ds.id, signal).then(
      (p) => { if (gen === this.gen) this.staticPrims = Array.isArray(p) ? p : []; },
      (e) => { if (gen === this.gen && !isAbort(e)) console.warn("static overlay unavailable:", e); });
    const layer = first ? this.selectLayer(first) : (this.updateHash(), Promise.resolve());
    await Promise.all([detector, overlay, layer]);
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
    this.updateHash();
  }

  /** Changes the current layer's display (cmap / vmin / vmax); `display.update` recorded. */
  setLayerDisp(patch: Partial<LayerDisp>): void {
    const lid = this.mapLayer;
    if (!lid || !this.disp[lid]) return;
    const t0 = performance.now();
    Object.assign(this.disp[lid], patch);
    this.drawNow("map");
    perf.record("display.update", performance.now() - t0);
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
    this.mode = m;
    if (m !== "roi") this.roiDrag = null;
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
    if (!p) return this.rsLeave();
    this.hoverT = performance.now();
    const q = pix(p);
    this.hoverRS = q;
    const L = this.mapImage;
    if (!p.inside || !L || !this.ds) { this.rsReadout = ""; return; }
    if (this.fixedRoi && !this.locked) this.setSel(this.roiAt(q));
    const v = L.data[q.y * L.width + q.x], g = this.ds.grid;
    const name = this.mapLayer === VIRTUAL_LIVE ? "virtual image" : this.layerMeta?.name ?? this.mapLayer ?? "";
    this.rsReadout = `(y ${q.y}, x ${q.x})  pose0 scan (${q.y + g[0]}, ${q.x + g[2]})   ${name}: ${fmt(v)}` +
      (this.mapUnit ? ` ${this.mapUnit}` : "");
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
    if (!p.inside || !this.mapImage) return;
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
    if (this.mode !== "roi" || !this.mapImage) return;
    if (this.roiFixed) this.roiMove = true;               // move the fixed-size ROI with the pointer
    else this.roiDrag = { a: pix(p), b: pix(p) };
  }

  rsMove(p: PointerPos): void {
    if (this.mode !== "roi") return;
    if (this.roiMove) { this.locked = true; this.setSel(this.roiAt(pix(p))); }
    else if (this.roiDrag) this.roiDrag = { a: this.roiDrag.a, b: pix(p) };
  }

  rsUp(p: PointerPos): void {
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
    const src = this.dpSource;
    return { rect: { y0: r.y0, y1: r.y1, x0: r.x0, x1: r.x1 }, poses: src === "all" ? null : [+src.slice(1)], inpaint: this.inpaint };
  }

  requestDP(): void {
    if (!this.sel) return;
    if (this.dpSource === "pacbed") { this.showPacbed(); return; }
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

  showPacbed(): void {
    if (!this.pacbed) return;
    this.dp = this.info = this.pacbed;
  }

  setSource(src: string): void {
    this.dpSource = src;
    if (this.sel && src !== "pacbed") this.requestDP();
    else { this.socket?.cancelDp(); this.socket?.prefetch([]); this.showPacbed(); }
  }

  setInpaint(on: boolean): void {
    this.inpaint = on;
    this.requestDP();
  }

  private onDp(f: DpFrame): void {
    if (this.dpSource === "pacbed") return;
    const [sy, sx] = this.sig;
    this.error = null;
    const shown: ShownDp = { image: { data: f.image, width: sx, height: sy }, hist: f.hist, hdr: f.hdr };
    this.dp = shown;
    this.drawNow("dp");                                    // the DP (and its overlay) first ...
    perf.record("dp.client", this.reqLag + (performance.now() - f.timing.received));
    this.reqLag = 0;
    this.info = shown;                                     // ... the info panel follows before the next paint
  }

  /** DP display (scale / cmap / min % / max %); `display.update` recorded. */
  setDpDisplay(patch: { scale?: Scale; cmap?: string; minPct?: number; maxPct?: number }): void {
    const t0 = performance.now();
    if (patch.scale) this.dpScale = patch.scale;
    if (patch.cmap) this.dpCmap = patch.cmap;
    if (patch.minPct != null) this.minPct = patch.minPct;
    if (patch.maxPct != null) this.maxPct = patch.maxPct;
    this.drawNow("dp");
    perf.record("display.update", performance.now() - t0);
  }

  // ---------------------------------------------------------------- DP pointer, keys

  dpHover(p: PointerPos | null): void {
    const dp = this.dp, c = this.ds?.calib;
    if (!p || !p.inside || !dp || !c) { this.dpReadout = ""; this.setHoverKey(null); return; }
    const q = pix(p), v = dp.image.data[q.y * dp.image.width + q.x], [cy, cx] = c.centre, K = this.k;
    const kx = (p.x - 0.5 - cx) * K.f, ky = (p.y - 0.5 - cy) * K.f;      // continuous k at the cursor
    const kr = Math.hypot(kx, ky), phi = (Math.atan2(ky, kx) * 180) / Math.PI;
    let s = `k (${kfmt(kx, K.d)}, ${kfmt(ky, K.d)}) ${K.u}  |k| ${kr.toFixed(K.d)} ${K.u}  φ ${phi.toFixed(0)}°  ` +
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

  setTool(t: Tool): void {
    this.tool = t;
    this.vdDrag = null;
    const preset = t.startsWith("preset:") ? this.ds?.detectors?.[+t.slice(7)] : null;
    if (t === "none" || !this.ds) this.det = null;
    else if (preset) this.det = withDetectorDefaults(preset.det, this.centre);
    else if (t === "ring") {                               // default ring 80-110 px on a 512 detector, scaled
      const m = Math.min(this.sig[0], this.sig[1]), [cy, cx] = this.centre;
      this.det = { kind: "ring", cy, cx, r0: Math.round((m * 5) / 32), r1: Math.round((m * 55) / 256) };
    } else this.det = null;
  }

  presetText(i: number): string {
    const p = this.presets[i];
    return p && this.ds ? detectorText(withDetectorDefaults(p.det, this.centre), this.ds.calib, this.kUnit) : "";
  }

  vdDown(p: PointerPos): void {
    const t = this.tool;
    if (t === "none" || t.startsWith("preset:")) return;
    const [cy, cx] = this.centre;
    this.vdDrag = t === "ring" ? { r: Math.hypot(p.y - cy - 0.5, p.x - cx - 0.5) } : { p };
    this.dpReadout = "";                                   // the readout line shows the detector while dragging
  }

  vdMove(p: PointerPos): void {
    const t = this.tool, d = this.vdDrag;
    if (!d) return;
    const [cy, cx] = this.centre;
    if (t === "ring" && d.r != null) {
      const r = Math.hypot(p.y - cy - 0.5, p.x - cx - 0.5);
      this.det = { kind: "ring", cy, cx, r0: Math.min(r, d.r), r1: Math.max(r, d.r) };
    } else if (t === "disk" && d.p) {
      this.det = { kind: "disk", cy: d.p.y - 0.5, cx: d.p.x - 0.5, r1: Math.hypot(p.y - d.p.y, p.x - d.p.x) };
    } else if (t === "rect" && d.p) {
      this.det = {
        kind: "rect", y0: Math.round(Math.min(p.y, d.p.y)), y1: Math.round(Math.max(p.y, d.p.y)),
        x0: Math.round(Math.min(p.x, d.p.x)), x1: Math.round(Math.max(p.x, d.p.x)),
      };
    }
  }

  vdUp(p: PointerPos | null): void {
    if (p) this.vdMove(p);
    this.vdDrag = null;
  }

  /** Starts a virtual image of the drawn detector (a new job cancels the running one). */
  compute(): void {
    if (!this.det || !this.socket) return;
    const prev = this.virt?.prev ?? (this.layerId === VIRTUAL_LIVE ? null : this.layerId);
    const rid = this.socket.requestVirtual([this.det], this.inpaint);
    this.virt = { rid, prev, shown: this.layerId === VIRTUAL_LIVE };
    this.vdProg = "starting…";
    this.vdProgress = 0;
  }

  cancelVirtual(): void {
    if (!this.virt) return;
    this.socket?.cancelVirtual();
    this.endVirtual("cancelled");
  }

  /** The job is over without a result: back to the layer shown before. */
  private endVirtual(text: string): void {
    const prev = this.virt?.prev ?? null;
    this.virt = null;
    this.vdProg = text;
    this.vdProgress = null;
    delete this.disp[VIRTUAL_LIVE];
    this.layers.delete(VIRTUAL_LIVE);
    if (this.layerId === VIRTUAL_LIVE || this.mapLayer === VIRTUAL_LIVE) {
      this.layerId = null;
      this.mapImage = null;
      this.mapLayer = null;
      const back = prev ?? this.layerList[0]?.id;
      if (back) void this.selectLayer(back);
    }
  }

  private onVirtual(f: VirtualFrame & { hists?: Histogram[] }): void {
    const v = this.virt, hdr = f.hdr;
    if (!v || hdr.rid !== v.rid) return;
    const [ny, nx] = hdr.shape, pct = Math.round((100 * hdr.done) / Math.max(1, hdr.total));
    this.error = null;
    if (!hdr.final) {                                      // live: the first image, rows below `done` still 0
      this.vdProg = `${pct} %`;
      this.vdProgress = pct;
      const range = hdr.ranges[0] ?? [0, 1], live: MapImage = { data: f.images[0], width: nx, height: ny, range };
      this.layers.set(VIRTUAL_LIVE, live);                 // selectable while it is computed
      if (!v.shown || this.layerId === VIRTUAL_LIVE) {     // shown from the first frame on, unless left meanwhile
        this.disp[VIRTUAL_LIVE] = { cmap: "gray", vmin: range[0], vmax: range[1] > range[0] ? range[1] : range[0] + 1 };
        this.layerId = VIRTUAL_LIVE;
        this.mapImage = live;
        this.mapLayer = VIRTUAL_LIVE;
        if (!v.shown) this.virt = { ...v, shown: true };
      }
      return;
    }
    this.vdProgress = null;
    this.vdProg = `done in ${hdr.seconds} s`;
    const ids = hdr.layers ?? [], names = hdr.names ?? [];
    const add: LayerInfo[] = [];
    ids.forEach((lid, j) => {
      if (!this.layerList.some((l) => l.id === lid) && !add.some((l) => l.id === lid))
        add.push({ id: lid, name: names[j] ?? lid, group: VIRTUAL_GROUP, cmap: "gray", symmetric: false, unit: "counts" });
      this.layers.set(lid, { data: f.images[j], width: nx, height: ny, range: hdr.ranges[j] ?? [0, 1],
                             hist: f.hists?.[j] ?? histogram(f.images[j]) });
    });
    if (add.length) {
      this.layerList = [...this.layerList, ...add];
      this.ds?.layers.push(...add);                        // session layers stay listed after a dataset switch
    }
    delete this.disp[VIRTUAL_LIVE];
    this.layers.delete(VIRTUAL_LIVE);
    this.virt = null;
    if (ids[0]) void this.selectLayer(ids[0]);
  }

  private onError(e: ErrorHeader): void {
    console.error("server:", e.message);
    this.error = e.message;
    if (this.virt && (e.rid === this.virt.rid || e.rid == null)) this.endVirtual(`failed: ${e.message}`);
  }

  /** A pointer gesture was cancelled (e.g. the browser took the pointer): drop half-drawn drags. */
  cancelDrag(): void {
    this.roiDrag = null;
    this.vdDrag = null;
  }

  // ================================================================ misc

  updateHash(): void {
    const ds = this.ds;
    if (!ds) return;
    const lid = this.layerId, meta = this.layerList.find((l) => l.id === lid);
    const v: ViewHash = { ds: ds.id, k: this.kUnit };
    if (lid && lid !== VIRTUAL_LIVE && meta?.group !== VIRTUAL_GROUP) v.layer = lid;   // session layers do not last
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
