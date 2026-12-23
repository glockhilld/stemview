// App state (state.svelte.ts) against a fake socket and fake REST: selection rules, dataset
// switches (no stale answers), URL hash, display defaults, DP contrast, virtual images, prefetch, shortcuts.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { DetectorInfo, DpFrame, DpQuery, LayerImage, SocketHandlers, ViewHash, ViewInfo } from "./lib/contracts";
import type { CalibValues, ComRequest, DatasetMeta, Detector, DpHeader, Prim, Result } from "./lib/protocol";
import { histogram, percentile } from "./lib/histogram";
import { createShortcuts } from "./lib/ui/shortcuts";
import { command, exportSubject } from "./exporting";
import { appShortcuts } from "./keys";
import { calibToml, CalibTool } from "./calibration.svelte";
import { defaultDisp, dpRange, neighbours, turned, VIRTUAL_LIVE, Viewer, type Deps, type SocketLike } from "./state.svelte";

// ------------------------------------------------------------------ fakes

class FakeSocket implements SocketLike {
  static all: FakeSocket[] = [];
  static last(): FakeSocket { return FakeSocket.all[FakeSocket.all.length - 1]; }
  reqs: DpQuery[] = [];
  prefetches: DpQuery[][] = [];
  virtuals: { dets: Detector[]; com?: ComRequest; inpaint: boolean; rid: number }[] = [];
  previews: { det: Detector; com?: ComRequest; rid: number }[] = [];
  kept: number[] = [];
  dropped: string[] = [];
  calibs: CalibValues[] = [];
  cancelledDp = 0;
  cancelledVirtual = 0;
  closed = false;
  private rid = 0;
  constructor(readonly ds: DatasetMeta, readonly h: SocketHandlers) { FakeSocket.all.push(this); }
  requestDp(q: DpQuery) { this.reqs.push(q); }
  prefetch(qs: DpQuery[]) { this.prefetches.push(qs); }
  cancelDp() { this.cancelledDp++; }
  requestVirtual(what: Detector[] | ComRequest, inpaint: boolean) {
    const rid = ++this.rid;
    this.virtuals.push(Array.isArray(what) ? { dets: what, inpaint, rid } : { dets: [], com: what, inpaint, rid });
    return rid;
  }
  requestPreview(what: Detector[] | ComRequest) {
    const rid = ++this.rid;
    this.previews.push(Array.isArray(what) ? { det: what[0], rid } : { det: what.region!, com: what, rid });
    return rid;
  }
  cancelVirtual() { this.cancelledVirtual++; }
  keep(image: number) { this.kept.push(image); return ++this.rid; }
  drop(layer: string) { this.dropped.push(layer); }
  setCalib(values: CalibValues) { this.calibs.push(values); }
  close() { this.closed = true; }
  // ---- server side
  live() { this.h.status({ state: "live", server: { op: "hello", protocol: 1, version: "0.3.0" } }); }
  /** Answers the latest request (every pixel = v). */
  answer(v = 1, result: Result | null = null, q = this.reqs[this.reqs.length - 1]) {
    const [sy, sx] = this.ds.sig, image = new Float32Array(sy * sx).fill(v), now = performance.now();
    const hdr: DpHeader = { op: "dp", rid: 1, ...q.rect, n: 1, total: v * sy * sx, max: v, ms: 3, enc: "dense", result };
    const f: DpFrame = { hdr, image, hist: histogram(image), cached: false, query: q, timing: { requested: now, received: now, decoded: now } };
    this.h.dp(f);
  }
  /** A frame of the virtual job `rid`: every pixel = rid (progress: only the first `done` rows, the rest 0). */
  virtual(rid: number, kind: "preview" | "progress" | "final", done = 1, range: [number, number] = [0, 5]) {
    const [ny, nx] = this.ds.shape, final = kind !== "progress", rows = final ? ny : done;
    const image = new Float32Array(ny * nx);
    image.fill(rid, 0, rows * nx);
    this.h.virtual({
      hdr: { op: "virtual", rid, k: 1, done: rows, total: ny, final, shape: [ny, nx], ranges: [range],
             names: [`virtual: det ${rid}`], ...(final ? { seconds: 1.5 } : {}), ...(kind === "preview" ? { preview: true, step: 2 } : {}) },
      images: [image],
    });
  }
  /** The server's answer to the last keep(). */
  answerKeep(id: string, name: string, rid = this.rid) { this.h.kept({ op: "kept", rid, layers: [id], names: [name] }); }
}

const CALIB = { centre: [3, 4] as [number, number], k_per_px: 0.5, k_unit: "mrad" as const, ht_kv: 20, mrad_per_px: 0.5,
                inv_nm_per_px: 0, scan_step: 1, scan_unit: "nm" };
const A: DatasetMeta = {
  id: "a", name: "A · 2 poses", shape: [20, 30], grid: [5, 25, 10, 40], sig: [8, 8], n_poses: 2, inpaint: true, calib: CALIB,
  layers: [
    { id: "exx", name: "εxx", group: "strain", cmap: "RdBu_r", symmetric: true, unit: "%" },
    { id: "total", name: "total", group: "images", cmap: "gray", symmetric: false, unit: "" },
  ],
  overlay_groups: [{ id: "fit", visible: true }, { id: "labels", visible: false }],
  detectors: [{ name: "spots", det: { kind: "spots", points: [[1, 1], [5, 5]], r: 2 } }],
  plugins: [{ id: "spot_strain", type: "spot_strain" }], preview: true,
};
const B: DatasetMeta = {                                   // no layers, no plugins, uncalibrated
  id: "b", name: "B", shape: [6, 6], grid: [0, 6, 0, 6], sig: [4, 4], n_poses: 1, inpaint: false,
  calib: { centre: [1.5, 1.5], k_per_px: 0, k_unit: "mrad", ht_kv: null, mrad_per_px: 0, inv_nm_per_px: 0, scan_step: 0, scan_unit: "nm" },
  layers: [], overlay_groups: [], detectors: [], plugins: [], preview: false,
};
const BF = { name: "BF", det: { kind: "disk" as const, cy: 1.5, cx: 1.5, r1: 1 } };
let auto: Pick<DetectorInfo, "frames" | "fit" | "detectors">;            // what /detector says besides the pattern

function layerImage(ds: DatasetMeta, v: number, range: [number, number]): LayerImage {
  const [h, w] = ds.shape, data = new Float32Array(h * w).fill(v);
  return { data, width: w, height: h, range, hist: histogram(data) };
}

interface Deferred<T> { promise: Promise<T>; resolve(v: T): void; reject(e: unknown): void }
function deferred<T>(): Deferred<T> {
  let resolve!: (v: T) => void, reject!: (e: unknown) => void;
  const promise = new Promise<T>((a, b) => { resolve = a; reject = b; });
  return { promise, resolve, reject };
}

let hash: ViewHash;
let layerCalls: string[];
let holdLayer: Map<string, Deferred<LayerImage>>;
let holdDetector: Deferred<void> | null;
let overlayFails: boolean;

function deps(datasets = [A, B]): Deps {
  return {
    fetchDatasets: async () => structuredClone(datasets),   // the app adds session layers to its copy
    fetchLayer: (ds, layer) => {
      layerCalls.push(`${ds}/${layer}`);
      const held = holdLayer.get(`${ds}/${layer}`);
      if (held) return held.promise;
      const meta = datasets.find((d) => d.id === ds)!;
      return Promise.resolve(layerImage(meta, layer === "exx" ? -1 : 7, layer === "exx" ? [-2, 3] : [1, 9]));
    },
    fetchDetector: async (ds, sig) => {
      await holdDetector?.promise;
      const n = sig[0] * sig[1], pacbed = new Float32Array(n).fill(100);
      return { pacbed, mask: new Uint8Array(n), hist: histogram(pacbed), ...auto };
    },
    fetchOverlay: async (ds) => {
      if (overlayFails) throw new Error("GET /overlay: 500");
      if (ds !== "a") return [];
      return [{ kind: "marker", cy: 1, cx: 1, shape: "plus", group: "fit", style: "primary", key: 0 }] as Prim[];
    },
    createSocket: (ds, h) => new FakeSocket(ds, h),
    readHash: () => ({ ...hash }),
    writeHash: (v) => { hash = { ...v }; },
  };
}

const settle = () => new Promise((r) => setTimeout(r, 0));
const P = (x: number, y: number, inside = true) => ({ x, y, inside });
const rect = (y0: number, x0: number, h = 1, w = 1) => ({ y0, x0, y1: y0 + h, x1: x0 + w });

let v: Viewer;
async function boot(h: ViewHash = {}, datasets?: DatasetMeta[]) {
  hash = h;
  v = new Viewer(deps(datasets));
  const ready = v.boot();
  if (!holdDetector) await ready;
  await settle();
  return FakeSocket.last();
}

beforeEach(() => {
  FakeSocket.all = [];
  layerCalls = [];
  holdLayer = new Map();
  holdDetector = null;
  overlayFails = false;
  auto = { frames: null, fit: { ok: false, reason: "none" }, detectors: [] };
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.spyOn(console, "warn").mockImplementation(() => {});
});
afterEach(() => { v?.destroy(); vi.restoreAllMocks(); });

// ------------------------------------------------------------------ pure helpers

describe("helpers", () => {
  it("default display: server range, symmetric layers symmetric", () => {
    expect(defaultDisp({ id: "e", name: "e", group: "g", cmap: "RdBu_r", symmetric: true, unit: "%" }, [-2, 3]))
      .toEqual({ cmap: "RdBu_r", vmin: -3, vmax: 3 });
    expect(defaultDisp(undefined, [1, 9])).toEqual({ cmap: "gray", vmin: 1, vmax: 9 });
  });

  it("DP range: max % of the non-zero pixels, min % of all (zeros included)", () => {
    const img = new Float32Array(1000);
    for (let i = 0; i < 100; i++) img[i] = i + 1;              // 900 zeros, 1..100
    const h = histogram(img);
    const r = dpRange(h, 50, 99.8);
    expect(r.vmin).toBe(0);                                     // the median of all pixels is a zero
    expect(r.vmax).toBeCloseTo(percentile(h, 99.8, true), 6);
    expect(r.vmax).toBeGreaterThan(99);
    expect(dpRange(histogram(new Float32Array(4)), 50, 99.8)).toEqual({ vmin: 0, vmax: 1e-6 });
  });

  it("arrow-key neighbours stay inside the grid", () => {
    expect(neighbours(rect(5, 5), [10, 10])).toHaveLength(4);
    expect(neighbours(rect(0, 0), [10, 10])).toEqual([rect(1, 0), rect(0, 1)]);
    expect(neighbours(rect(0, 0, 10, 10), [10, 10])).toEqual([]);
  });
});

// ------------------------------------------------------------------ boot, hash

describe("boot and URL hash", () => {
  it("opens the first dataset, shows the PACBED and the first layer, writes the hash", async () => {
    const s = await boot();
    expect(v.ds?.id).toBe("a");
    expect(v.layerId).toBe("exx");
    expect(v.mapImage?.width).toBe(30);
    expect(v.disp.exx).toEqual({ cmap: "RdBu_r", vmin: -3, vmax: 3 });
    expect(v.dp?.hdr).toBeNull();
    expect(v.position.where).toBe("PACBED (whole scan)");
    expect(v.kUnit).toBe("mrad");
    expect(v.groups).toEqual({ fit: true, labels: false });
    expect(v.staticPrims).toHaveLength(1);
    expect(hash).toEqual({ ds: "a", layer: "exx", k: "mrad" });
    expect(s.reqs).toEqual([]);
    expect(v.dsSummary).toBe("scan 20×30 · 2 pose(s) · 0.5 mrad/px · 20 kV · centre (3.0, 4.0)");
    expect(v.sources.map((o) => o.value)).toEqual(["all", "p0", "p1", "pacbed", "max"]);
  });

  it("restores dataset, layer, k and a locked ROI from the hash", async () => {
    const s = await boot({ ds: "a", layer: "total", k: "px", y: 3, x: 4, h: 2, w: 5 });
    expect(v.layerId).toBe("total");
    expect(v.kUnit).toBe("px");
    expect(v.mode).toBe("roi");
    expect(v.locked).toBe(true);
    expect(v.sel).toEqual(rect(3, 4, 2, 5));
    expect(v.roi).toEqual({ y0: 3, x0: 4, h: 2, w: 5 });
    expect(s.reqs[0]).toEqual({ rect: rect(3, 4, 2, 5), poses: null, inpaint: true });
    s.answer(2);
    expect(v.position.where).toBe("ROI y 3–4, x 4–8 (10 px)");
    expect(v.roiNote).toBe(true);                               // plugins, no result for the rectangle
    expect(hash).toEqual({ ds: "a", layer: "total", k: "px", y: 3, x: 4, h: 2, w: 5 });
  });

  it("a locked pixel from the hash is clamped to the grid; unknown ds / layer fall back", async () => {
    const s = await boot({ ds: "nope", layer: "nope", y: 99, x: 7 });
    expect(v.ds?.id).toBe("a");
    expect(v.layerId).toBe("exx");
    expect(v.mode).toBe("point");
    expect(s.reqs[0].rect).toEqual(rect(19, 7));
  });

  it("a failed dataset list shows `failed` in the pill", async () => {
    v = new Viewer({ ...deps(), fetchDatasets: async () => { throw new Error("GET /api/v1/datasets/: 403"); } });
    await v.boot();
    expect(v.pill).toEqual({ state: "failed", message: "GET /api/v1/datasets/: 403" });
  });

  it("a failing static overlay is caught (no overlay)", async () => {
    overlayFails = true;
    await boot();
    expect(v.staticPrims).toEqual([]);
    expect(v.error).toBeNull();
  });
});

// ------------------------------------------------------------------ point mode

describe("point mode", () => {
  it("hover = live DP; leaving goes back to the PACBED and cancels", async () => {
    const s = await boot();
    v.rsHover(P(4.5, 2.2));
    expect(v.sel).toEqual(rect(2, 4));
    expect(s.reqs.at(-1)).toEqual({ rect: rect(2, 4), poses: null, inpaint: true });
    expect(v.rsReadout).toBe("(y 2, x 4)  pose0 scan (7, 14)   εxx: -1 %");
    v.rsHover(P(4.9, 2.9));                                      // same pixel: no new request
    expect(s.reqs).toHaveLength(1);
    s.answer(5);
    expect(v.dp?.hdr?.y0).toBe(2);
    expect(v.info).toBe(v.dp);
    expect(v.position).toEqual({ where: "grid (y 2, x 4) · pose0 scan (7, 14)", detail: "1 frames · 320 counts · 3 ms", merged: false });
    v.rsHover(null);
    expect(v.sel).toBeNull();
    expect(s.cancelledDp).toBe(1);
    expect(v.dp?.hdr).toBeNull();
    expect(v.rsReadout).toBe("");
  });

  it("leaving the map before the mean pattern has arrived still ends at the mean pattern", async () => {
    holdDetector = deferred<void>();
    const s = await boot();
    v.rsHover(P(3.5, 4.5));
    s.answer(3);
    v.rsLeave();
    expect(v.dp?.hdr).toBeTruthy();                                // nothing else to show yet
    holdDetector.resolve();
    await settle();
    expect([v.dp?.hdr, v.dp?.image.data[0]]).toEqual([null, 100]);
  });

  it("outside the image: no selection change", async () => {
    const s = await boot();
    v.rsHover(P(-1, 3, false));
    expect(v.sel).toBeNull();
    expect(s.reqs).toEqual([]);
  });

  it("click locks, click on the locked pixel unlocks; the hash follows", async () => {
    const s = await boot();
    v.rsHover(P(1.5, 1.5));
    v.rsClick(P(1.5, 1.5));
    expect(v.locked).toBe(true);
    expect(hash).toMatchObject({ y: 1, x: 1 });
    v.rsHover(P(8.5, 8.5));                                      // locked: hover does not move it
    expect(v.sel).toEqual(rect(1, 1));
    v.rsHover(null);                                             // nor does leaving
    expect(v.sel).toEqual(rect(1, 1));
    v.rsClick(P(1.2, 1.7));
    expect(v.locked).toBe(false);
    expect(hash.y).toBeUndefined();
    expect(s.prefetches.at(-1)).toEqual([]);
  });

  it("arrows move the lock (Shift x10, clamped) and prefetch the four neighbours", async () => {
    const s = await boot();
    v.locked = true;
    v.setSel(rect(5, 5));
    expect(s.prefetches.at(-1)!.map((q) => q.rect)).toEqual([rect(4, 5), rect(6, 5), rect(5, 4), rect(5, 6)]);
    v.move(0, 1);
    expect(v.sel).toEqual(rect(5, 6));
    v.move(10, 0);
    expect(v.sel).toEqual(rect(15, 6));
    v.move(10, 0);
    expect(v.sel).toEqual(rect(19, 6));                         // clamped to the grid
    expect(s.reqs.map((q) => q.rect.y0)).toEqual([5, 5, 15, 19]);
    v.unlock();
    expect(v.locked).toBe(false);
    expect(s.prefetches.at(-1)).toEqual([]);
  });

  it("DP source and inpaint go into the query; PACBED stops requests", async () => {
    const s = await boot();
    v.rsHover(P(3.5, 3.5));
    v.setSource("p1");
    expect(s.reqs.at(-1)).toEqual({ rect: rect(3, 3), poses: [1], inpaint: true });
    v.setInpaint(false);
    expect(s.reqs.at(-1)).toEqual({ rect: rect(3, 3), poses: [1], inpaint: false });
    s.answer(3, { prims: [], tables: [] });
    expect(v.position.merged).toBe(true);                       // single pose shown, analysis of the merged data
    v.setSource("pacbed");
    expect(v.dp?.hdr).toBeNull();
    expect(s.cancelledDp).toBe(1);
    const n = s.reqs.length;
    v.rsHover(P(6.5, 6.5));
    expect(s.reqs).toHaveLength(n);
    s.answer(9);                                                // a late frame does not replace the PACBED
    expect(v.dp?.hdr).toBeNull();
  });
});

// ------------------------------------------------------------------ ROI mode

describe("ROI mode", () => {
  it("drag = rectangle (locked), inputs follow; typing inputs locks that ROI", async () => {
    const s = await boot();
    v.setMode("roi");
    v.rsHover(P(3.5, 3.5));
    expect(s.reqs).toEqual([]);                                 // no live hover in free ROI mode
    v.rsDown(P(10.2, 8.7));
    v.rsMove(P(4.1, 2.3));
    expect(v.roiDrag).toEqual({ a: { y: 8, x: 10 }, b: { y: 2, x: 4 } });
    v.rsUp(P(4.1, 2.3));
    expect(v.roiDrag).toBeNull();
    expect(v.locked).toBe(true);
    expect(v.sel).toEqual({ y0: 2, y1: 9, x0: 4, x1: 11 });
    expect(v.roi).toEqual({ y0: 2, x0: 4, h: 7, w: 7 });
    expect(s.reqs.at(-1)!.rect).toEqual({ y0: 2, y1: 9, x0: 4, x1: 11 });
    v.roi.y0 = 18; v.roi.h = 5;                                 // y0 + h beyond the grid: clamped
    v.roiFromInputs();
    expect(v.sel).toEqual({ y0: 15, y1: 20, x0: 4, x1: 11 });
    expect(v.roi.y0).toBe(15);
    expect(hash).toMatchObject({ y: 15, x: 4, h: 5, w: 7 });
  });

  it("a click without drag in free ROI mode leaves no rectangle behind", async () => {
    await boot();
    v.setMode("roi");
    v.rsDown(P(3, 3));
    v.rsClick(P(3, 3));
    expect(v.roiDrag).toBeNull();
    expect(v.sel).toBeNull();
  });

  it("fixed size: follows the cursor, click locks / unlocks, drag moves, leave -> PACBED", async () => {
    const s = await boot();
    v.setMode("roi");
    v.roi.h = 4; v.roi.w = 6;
    v.rsHover(P(10.5, 10.5));
    v.setRoiFixed(true);                                         // switching on follows the pointer at once
    expect(v.sel).toEqual({ y0: 8, y1: 12, x0: 7, x1: 13 });
    v.rsHover(P(0.5, 0.5));
    expect(v.sel).toEqual({ y0: 0, y1: 4, x0: 0, x1: 6 });      // kept inside the grid
    v.rsClick(P(20.5, 15.5));
    expect(v.locked).toBe(true);
    expect(v.sel).toEqual({ y0: 13, y1: 17, x0: 17, x1: 23 });
    v.rsHover(P(2.5, 2.5));
    expect(v.sel).toEqual({ y0: 13, y1: 17, x0: 17, x1: 23 });  // locked
    v.rsDown(P(20.5, 15.5));
    v.rsMove(P(25.5, 10.5));
    expect(v.sel).toEqual({ y0: 8, y1: 12, x0: 22, x1: 28 });
    v.rsUp(P(25.5, 10.5));
    v.rsClick(P(23.5, 9.5));                                      // inside the locked ROI: unlock
    expect(v.locked).toBe(false);
    v.rsHover(null);
    expect(v.sel).toBeNull();
    expect(v.dp?.hdr).toBeNull();
    expect(s.cancelledDp).toBe(1);
  });
});

// ------------------------------------------------------------------ layers and display

describe("layers and display", () => {
  it("per-layer display settings survive switching; auto = the server range", async () => {
    await boot();
    v.setLayerDisp({ vmin: -0.5, vmax: 0.5, cmap: "PiYG" });
    await v.selectLayer("total");
    expect(v.mapDisplay).toEqual({ cmap: "gray", vmin: 1, vmax: 9, scale: "linear" });
    await v.selectLayer("exx");
    expect(v.mapDisplay).toEqual({ cmap: "PiYG", vmin: -0.5, vmax: 0.5, scale: "linear" });
    expect(layerCalls).toEqual(["a/exx", "a/total"]);            // fetched once each
    v.autoRange();
    expect(v.disp.exx).toEqual({ cmap: "PiYG", vmin: -3, vmax: 3 });
    expect(hash.layer).toBe("exx");
  });

  it("while a new layer loads, the old map, its display and readout stay; a failed load reverts the select", async () => {
    holdLayer.set("a/total", deferred<LayerImage>());
    await boot();
    expect(v.mapLayer).toBe("exx");
    const pending = v.selectLayer("total");
    expect(v.layerId).toBe("total");                              // the select shows the choice at once
    expect(v.mapLayer).toBe("exx");
    expect(v.mapDisplay).toEqual({ cmap: "RdBu_r", vmin: -3, vmax: 3, scale: "linear" });
    expect(v.mapUnit).toBe("%");
    v.rsHover(P(2.5, 1.5));
    expect(v.rsReadout).toContain("εxx: ");
    holdLayer.get("a/total")!.reject(new Error("GET layers/total: 500"));
    await pending;
    expect(v.layerId).toBe("exx");
    expect(v.mapLayer).toBe("exx");
    expect(v.error).toContain("500");
  });

  it("DP display follows the histogram and the contrast settings", async () => {
    const s = await boot();
    v.rsHover(P(1.5, 1.5));
    s.answer(4);
    expect(v.dpDisplay).toEqual({ cmap: "inferno", scale: "log", vmin: 2, vmax: 4 });   // min(lo, hi / 2)
    v.setDpDisplay({ minPct: 0, scale: "sqrt", cmap: "gray" });
    expect(v.dpDisplay).toEqual({ cmap: "gray", scale: "sqrt", vmin: 2, vmax: 4 });
  });

  it("k unit: offered units, kept in the hash and across datasets; px only when uncalibrated", async () => {
    await boot();
    expect(v.units).toEqual(["mrad", "px"]);
    v.setKUnit("px");
    expect(hash.k).toBe("px");
    await v.openDataset("b");
    expect(v.units).toEqual(["px"]);
    expect(v.kUnit).toBe("px");
    await v.openDataset("a");
    expect(v.kUnit).toBe("px");                                   // the choice is kept
  });

  it("DP hover readout: k from the centre, |k|, φ, detector pixel, value, hovered key", async () => {
    const s = await boot();
    v.rsHover(P(1.5, 1.5));
    s.answer(4, { prims: [], tables: [{ kind: "table", title: "spots", key_label: "spot", columns: [], note: null,
                                        rows: [{ key: 0, cells: [], style: null, warn: [] }] }] });
    const vi: ViewInfo = { scale: 10, px: (n) => n / 10, width: 8, height: 8, visible: { x0: 0, y0: 0, x1: 8, y1: 8 } };
    v.views.dp = { flush() {}, fit() {}, viewInfo: () => vi };
    v.dpHover(P(1.5, 1.5));                                       // on the keyed marker at (1, 1)
    expect(v.dpReadout).toBe("k (-1.50, -1.00) mrad  |k| 1.80 mrad  φ -146°  det (1, 1)  I 4   spot 0");
    expect(v.hoverKey).toBe(0);
    v.dpHover(null);
    expect(v.dpReadout).toBe("");
    expect(v.hoverKey).toBeNull();
  });
});

// ------------------------------------------------------------------ dataset switch

describe("dataset switch", () => {
  it("closes the old socket first and drops late answers of the old dataset", async () => {
    const held = deferred<LayerImage>();
    holdLayer.set("a/exx", held);
    hash = {};
    v = new Viewer(deps());
    const booting = v.boot();
    await settle();
    const sa = FakeSocket.last();
    v.rsHover(P(1.5, 1.5));                                       // no map yet: no hover
    expect(sa.reqs).toEqual([]);
    const opening = v.openDataset("b");
    expect(sa.closed).toBe(true);
    const sb = FakeSocket.last();
    expect(sb).not.toBe(sa);
    held.resolve(layerImage(A, 1, [0, 1]));                       // the old dataset's layer arrives late
    await Promise.all([booting, opening]);
    await settle();
    expect(v.ds?.id).toBe("b");
    expect([v.layerId, v.mapLayer, v.mapImage?.width]).toEqual([null, null, 6]);      // the empty map of B's scan
    expect(v.layerList).toEqual([]);
    sa.answer(3, null, { rect: rect(1, 1), poses: null, inpaint: true });   // the old socket's handlers are dead
    expect(v.dp?.hdr ?? null).toBeNull();
    expect(v.dp?.image.width).toBe(4);                            // B's PACBED
    expect(hash).toEqual({ ds: "b", k: "px" });
  });

  it("drops selection, overlays, virtual job and errors; overlay group choices are kept", async () => {
    const s = await boot();
    v.setGroup("labels", true);
    v.locked = true;
    v.setSel(rect(2, 2));
    s.answer(1);
    v.setTool("ring");
    v.compute();
    v.error = "x";
    await v.openDataset("b");
    expect([v.sel, v.locked, v.virt, v.error, v.det, v.tool]).toEqual([null, false, null, null, null, "none"]);
    expect(v.staticPrims).toEqual([]);
    await v.openDataset("a");
    expect(v.groups).toEqual({ fit: true, labels: true });
  });
});

// ------------------------------------------------------------------ virtual detector

describe("virtual detector", () => {
  it("ring default, drag radially; preset with the DP centre filled in", async () => {
    await boot();
    v.setTool("ring");
    expect(v.det).toEqual({ kind: "ring", cy: 3, cx: 4, r0: 1, r1: 2 });   // 8 px detector, scaled defaults
    v.vdDown(P(4.5 + 3, 3.5));
    v.vdUp(P(4.5 + 5, 3.5));
    expect(v.det).toEqual({ kind: "ring", cy: 3, cx: 4, r0: 3, r1: 5 });
    expect(v.vdText).toBe("ring r 1.50–2.50 mrad");
    v.setTool("disk");
    expect(v.det).toBeNull();
    expect(v.vdText).toBe("drag on the DP");
    v.vdDown(P(2.5, 2.5));
    v.vdMove(P(2.5, 5.5));
    expect(v.det).toEqual({ kind: "disk", cy: 2, cx: 2, r1: 3 });
    v.setTool("preset:0");
    expect(v.det).toEqual(A.detectors[0].det);
    expect(v.vdLine).toMatch(/^virtual detector spots: 2 disks, r 1.00 mrad/);
  });

  it("complete detectors are computed at once; a drag sends previews and, on release, one exact job", async () => {
    const s = await boot();
    v.setTool("disk");
    expect(s.virtuals).toEqual([]);                               // nothing drawn yet
    v.vdDown(P(2.5, 2.5));
    v.vdMove(P(2.5, 3.5));
    v.vdMove(P(2.5, 4.5));
    expect(s.previews.map((p) => (p.det as { r1: number }).r1)).toEqual([1, 2]);
    expect(s.virtuals).toEqual([]);
    v.vdUp(P(2.5, 5.5));
    expect(s.virtuals.map((x) => (x.dets[0] as { r1: number }).r1)).toEqual([3]);
    v.vdDown(P(2.5, 2.5));
    v.vdUp(null);                                                  // a click changes nothing
    expect(s.virtuals.length).toBe(1);
    v.setTool("ring");
    expect(s.virtuals.length).toBe(2);
    expect(s.virtuals[1].inpaint).toBe(true);
    v.setInpaint(false);                                           // also while the first one is being computed
    expect(s.virtuals.map((x) => x.inpaint)).toEqual([true, true, false]);
    s.virtual(s.virtuals[2].rid, "final");
    v.setTool("none");
    v.setInpaint(true);                                            // the image on screen, although no tool is active
    expect(s.virtuals.at(-1)).toMatchObject({ inpaint: true, dets: s.virtuals[1].dets });
  });

  it("previews are shown as they come, also late ones; the exact image fills in over the last preview", async () => {
    const s = await boot();
    v.setTool("rect");
    v.vdDown(P(1.5, 1.5));
    v.vdMove(P(3.5, 3.5));
    v.vdMove(P(4.5, 4.5));
    const [a, b] = s.previews.map((p) => p.rid);
    s.virtual(a, "preview");                                       // the pointer is already further
    expect([v.layerId, v.live?.state, v.mapImage?.data[0], v.vdBadge]).toEqual([VIRTUAL_LIVE, "preview", a, "live"]);
    s.virtual(b, "preview");
    expect(v.mapImage?.data[0]).toBe(b);
    v.keep();
    expect(s.kept).toEqual([]);                                    // a preview cannot be kept
    v.vdUp(P(4.5, 4.5));
    const rid = s.virtuals[0].rid;
    s.virtual(s.previews.at(-1)!.rid, "preview");                  // too late: the exact job has started
    expect(v.mapImage?.data[0]).toBe(b);
    s.virtual(rid, "progress", 5);
    expect([v.mapImage?.data[0], v.mapImage?.data[5 * 30], v.live?.state]).toEqual([rid, b, "partial"]);
    s.virtual(rid, "final");
    expect([v.mapImage?.data[5 * 30], v.live?.state, v.live?.name]).toEqual([rid, "exact", `virtual: det ${rid}`]);
    v.setTool("ring");
    s.virtual(s.virtuals[1].rid, "progress", 5);
    expect(v.mapImage?.data[5 * 30]).toBe(0);                      // another detector: its rows are not mixed in
    expect(v.mapName).toBe(`virtual: det ${s.virtuals[1].rid}`);    // ... nor is its name
  });

  it("without previews (chunked data) a drag computes on release only", async () => {
    const s = await boot({ ds: "b" });
    v.setTool("rect");
    v.vdDown(P(0.2, 0.2));
    v.vdMove(P(2.7, 3.1));
    expect(s.previews).toEqual([]);
    v.vdUp(P(2.7, 3.1));
    expect(s.virtuals.length).toBe(1);
  });

  it("progress shows the live image; it is no layer until kept, and a kept one can be removed", async () => {
    const s = await boot();
    s.live();
    v.setTool("ring");
    const rid = s.virtuals[0].rid;
    s.virtual(rid, "progress", 5);
    expect([v.layerId, v.vdProgress, v.vdBadge, v.mapImage?.data[0]]).toEqual([VIRTUAL_LIVE, 25, "25 %", rid]);
    s.virtual(rid, "final");
    expect(v.virt).toBeNull();
    expect([v.vdProg, v.vdBadge, v.layerId]).toEqual(["done in 1.5 s", "done", VIRTUAL_LIVE]);
    expect(v.disp[VIRTUAL_LIVE]).toEqual({ cmap: "gray", vmin: 0, vmax: 5 });
    expect(v.layerList.map((l) => l.id)).toEqual(["exx", "total"]);
    v.setLayerDisp({ cmap: "magma" });
    v.keep();
    v.keep();                                                      // pressed twice: one layer
    expect(s.kept).toEqual([rid]);
    s.answerKeep("virtual_9_0", "virtual: ring");
    await settle();
    expect([v.layerId, v.live]).toEqual(["virtual_9_0", null]);
    expect(v.layerList.at(-1)).toMatchObject({ id: "virtual_9_0", group: "virtual", name: "virtual: ring" });
    expect(v.disp["virtual_9_0"].cmap).toBe("magma");
    expect(hash.layer).toBeUndefined();
    expect(layerCalls).toEqual(["a/exx"]);                        // the kept image is not fetched again
    v.dropLayer("exx");                                            // the dataset's own maps stay
    expect(s.dropped).toEqual([]);
    v.dropLayer("virtual_9_0");
    await settle();
    expect(s.dropped).toEqual(["virtual_9_0"]);
    expect([v.layerId, v.layerList.map((l) => l.id)]).toEqual(["exx", ["exx", "total"]]);
  });

  it("the detector moved on before keep was answered: the kept image is the one that was shown", async () => {
    const s = await boot();
    s.live();
    v.setTool("ring");
    const rid = s.virtuals[0].rid;
    s.virtual(rid, "final");
    v.keep();
    v.setTool("preset:0");
    expect(v.canKeep).toBe(false);                                 // the image on screen is not the detector's
    s.virtual(s.virtuals[1].rid, "final");
    s.answerKeep("virtual_9_0", "virtual: ring", s.virtuals[1].rid - 1);
    expect(v.mapImage?.data[0]).toBe(s.virtuals[1].rid);
    await v.selectLayer("virtual_9_0");
    expect(v.mapImage?.data[0]).toBe(rid);
  });

  it("a refused keep says so and can be tried again", async () => {
    const s = await boot();
    s.live();
    v.setTool("ring");
    s.virtual(s.virtuals[0].rid, "final");
    v.keep();
    s.h.error({ op: "error", rid: s.virtuals[0].rid + 1, message: "ValueError: no finished virtual image to keep" });
    expect([v.pill.message, v.canKeep, v.live?.state]).toEqual(["ValueError: no finished virtual image to keep", true, "exact"]);
  });

  it("after a reconnect the image is computed again: the new connection cannot keep the old one's", async () => {
    const s = await boot();
    s.live();
    v.setTool("ring");
    s.virtual(s.virtuals[0].rid, "final");
    expect(v.canKeep).toBe(true);
    s.h.status({ state: "retrying", message: "connection lost (1006)" });
    expect(v.canKeep).toBe(false);
    v.dropLayer("total");
    s.live();
    expect(s.virtuals.map((x) => x.dets)).toEqual([s.virtuals[0].dets, s.virtuals[0].dets]);
    s.virtual(s.virtuals[1].rid, "final");
    v.keep();
    expect(s.kept).toEqual([s.virtuals[1].rid]);
  });

  it("the contrast of an image finished while another map is shown is that of the whole image", async () => {
    const s = await boot();
    v.setTool("ring");
    const rid = s.virtuals[0].rid;
    s.virtual(rid, "progress", 2, [0, 1]);
    await v.selectLayer("total");
    s.virtual(rid, "final", 0, [0, 500]);
    await v.selectLayer(VIRTUAL_LIVE);
    expect(v.disp[VIRTUAL_LIVE]).toMatchObject({ vmin: 0, vmax: 500 });
  });

  it("a kept image removed in another window: its entry goes, and the dataset is not left blank", async () => {
    auto = { frames: null, fit: { ok: false, reason: "none" }, detectors: [BF] };
    const kept = { id: "virtual_1_0", name: "old", group: "virtual", cmap: "gray", symmetric: false, unit: "" };
    const gone = deferred<LayerImage>();
    holdLayer.set("b/virtual_1_0", gone);
    const opening = boot({ ds: "b" }, [A, { ...B, layers: [kept] }]);
    gone.reject(new Error("GET: 404"));
    const s = await opening;
    expect([v.layerList, v.ds?.layers, v.mapImage?.width]).toEqual([[], [], 6]);
    expect([v.tool, s.virtuals.length]).toEqual(["preset:0", 1]);
  });

  it("kept virtual images stay listed after switching datasets and back", async () => {
    const s = await boot();
    s.live();
    v.setTool("ring");
    s.virtual(s.virtuals[0].rid, "final");
    v.keep();
    s.answerKeep("virtual_9_0", "virtual: ring");
    await v.openDataset("b");
    await v.openDataset("a");
    await settle();
    expect(v.layerList.map((l) => l.id)).toEqual(["exx", "total", "virtual_9_0"]);
    expect(v.live).toBeNull();
  });

  it("picking the live entry before the first frame fetches nothing; the first frame is shown", async () => {
    const s = await boot();
    v.setTool("ring");
    const rid = s.virtuals[0].rid;
    await v.selectLayer("total");
    await v.selectLayer(VIRTUAL_LIVE);
    expect(layerCalls).toEqual(["a/exx", "a/total"]);
    expect(v.error).toBeFalsy();
    s.virtual(rid, "progress", 5);
    expect(v.mapLayer).toBe(VIRTUAL_LIVE);
    expect(v.mapImage?.data[0]).toBe(rid);
    await v.selectLayer("total");
    s.virtual(rid, "final");
    expect(v.layerId).toBe("total");                               // left meanwhile: not pulled back
  });

  it("an error ends the job and returns to the previous layer; cancel too", async () => {
    const s = await boot();
    v.setTool("ring");
    s.virtual(s.virtuals[0].rid, "progress");
    s.h.error({ op: "error", rid: s.virtuals[0].rid, message: "MemoryError" });
    await settle();
    expect(v.vdProg).toBe("failed: MemoryError");
    expect(v.vdBadge).toBe("failed");
    expect(v.vdLine).toBe("virtual detector: ring r 0.50–1.00 mrad · failed: MemoryError");
    expect(v.layerId).toBe("exx");
    expect(v.pill).toEqual({ state: "connecting", message: undefined });
    s.live();
    expect(v.pill).toEqual({ state: "live", message: undefined });   // a status change clears the error
    s.h.error({ op: "error", rid: null, message: "MemoryError" });
    expect(v.pill).toEqual({ state: "error", message: "MemoryError" });
    s.h.status({ state: "retrying", message: "connection lost (1006)" });
    s.live();
    expect(v.pill.state).toBe("live");
    v.compute();
    s.virtual(s.virtuals[1].rid, "progress");
    v.cancelVirtual();
    await settle();
    expect(s.cancelledVirtual).toBe(1);
    expect(v.vdProg).toBe("cancelled");
    expect(v.layerId).toBe("exx");
  });

  it("a dataset without maps can be hovered at once and gets the first automatic detector's image", async () => {
    auto = { frames: [10, 36], fit: { ok: true, centre: [1.5, 1.5], radius: 1 }, detectors: [BF] };
    const s = await boot({ ds: "b" });
    expect([v.layerId, v.mapLayer]).toEqual([null, null]);
    expect([v.mapImage?.width, v.mapImage?.height]).toEqual([6, 6]);
    expect(hash).toEqual({ ds: "b", k: "px" });
    expect(v.position.where).toBe("mean DP (10 of 36 frames)");
    expect(v.position.detail).toBe("bright-field disk: r 1.0 px at (1.5, 1.5)");
    v.rsHover(P(1.5, 1.5));
    expect(s.reqs.at(-1)).toEqual({ rect: rect(1, 1), poses: null, inpaint: true });
    expect(v.rsReadout).toBe("(y 1, x 1)  pose0 scan (1, 1)");      // no value: there is no map yet
    expect(v.presets).toEqual([BF]);
    expect([v.tool, v.det]).toEqual(["preset:0", BF.det]);
    s.virtual(s.virtuals[0].rid, "progress", 2);
    v.cancelVirtual();
    expect([v.layerId, v.mapImage?.data[0]]).toEqual([null, 0]);   // back to the empty map, still there to hover
    v.compute();
    s.virtual(s.virtuals[1].rid, "final");
    expect(v.layerId).toBe(VIRTUAL_LIVE);
  });

  it("automatic detectors come after the plugins' and are not computed when there are maps", async () => {
    auto = { frames: null, fit: { ok: false, reason: "no disk found" }, detectors: [BF] };
    const s = await boot();
    expect(v.presets.map((p) => p.name)).toEqual(["spots", "BF"]);
    expect([v.tool, s.virtuals.length]).toEqual(["none", 0]);
    expect(v.position.detail).toBe("no bright-field disk: no disk found");
    v.setTool("preset:1");
    expect(v.det).toEqual(BF.det);
  });
});

// ------------------------------------------------------------------ shortcuts

describe("centre of mass", () => {
  const DISPLAY = { cmap: "RdBu_r", symmetric: true, unit: "mrad", range: null };
  /** The final answer to the latest CoM request. */
  function com(sock: FakeSocket, more: object = {}, preview = false) {
    const r = preview ? sock.previews.at(-1)! : sock.virtuals.at(-1)!, [ny, nx] = sock.ds.shape;
    sock.h.virtual({
      hdr: { op: "virtual", rid: r.rid, k: 1, done: ny, total: ny, final: true, shape: [ny, nx], ranges: [[-1, 3]], names: [r.com!.maps[0]],
             display: [DISPLAY], seconds: 0, ...(preview ? { preview: true, step: 1 } : {}),
             com: { maps: r.com!.maps, region: "r < 9 px", pose: 0, rotation_deg: null, flip: null, bad: { hot: 1, dead: 0 },
                    fit: { ok: true, rotation_deg: 100, flip: null, quality: 0.9 } }, ...more },
      images: [new Float32Array(ny * nx).fill(r.rid)],
    });
  }

  it("a quantity is computed at once, with the detector as its region; back to the sum", async () => {
    const s = await boot();
    v.setQuantity("x");
    expect(s.virtuals.at(-1)!.com).toEqual({ maps: ["x"], region: null, descan: true, highpass: 0, pose: 0 });
    com(s);
    expect([v.mapLayer, v.mapUnit, v.mapName, v.vdText]).toEqual([VIRTUAL_LIVE, "mrad", "x", "r < 9 px"]);
    expect(v.mapDisplay).toEqual({ cmap: "RdBu_r", vmin: -3, vmax: 3, scale: "linear" });
    v.setTool("ring");
    expect(s.virtuals.at(-1)!.com!.region).toEqual(v.det);
    v.setQuantity("sum");
    expect(s.virtuals.at(-1)).toEqual({ dets: [v.det], inpaint: true, rid: expect.any(Number) });
    v.setQuantity("icom");
    v.setTool("none");
    expect(s.virtuals.at(-1)!.com).toMatchObject({ maps: ["icom"], region: null });
  });

  it("a preset made from the bright-field disk is no region for the CoM; a plugin's stays", async () => {
    auto = { frames: null, fit: { ok: false, reason: "" }, detectors: [BF] };
    const s = await boot();
    v.setTool("preset:1");
    v.setQuantity("x");
    expect([v.tool, s.virtuals.at(-1)!.com!.region]).toEqual(["none", null]);
    v.setQuantity("sum");
    v.setTool("preset:0");
    v.setQuantity("x");
    expect(s.virtuals.at(-1)!.com!.region).toEqual(A.detectors[0].det);
  });

  it("a colormap picked by hand stays while the kind of map stays", async () => {
    const s = await boot();
    v.setQuantity("x"); com(s);
    v.setLayerDisp({ cmap: "PiYG" });
    v.setQuantity("y"); com(s);
    expect(v.mapDisplay.cmap).toBe("PiYG");
    v.setQuantity("direction"); com(s, { display: [{ cmap: "hue", symmetric: false, unit: "°", range: [-180, 180] }], ranges: [[-180, 180]] });
    expect(v.mapDisplay).toMatchObject({ cmap: "hue", vmin: -180, vmax: 180 });
  });

  it("sliders preview, also on chunked data once the sums are known; letting go computes", async () => {
    const s = await boot({ ds: "b" });
    v.setQuantity("icom");
    v.setCom({ highpass: 5 }, false);
    expect(s.previews).toHaveLength(0);                     // nothing computed yet: it would read all the data
    com(s);
    v.setCom({ highpass: 9 }, false);
    v.setRotation({ rotation_deg: 40 }, false);
    expect(s.previews.map((p) => [p.com!.highpass, p.com!.rotation_deg])).toEqual([[9, undefined], [9, 40]]);
    com(s, {}, true);
    expect(v.live!.state).toBe("preview");
    v.setCom({ pose: 1 }, false);
    expect(s.previews).toHaveLength(2);                     // another pose: other sums
    v.setCom({ pose: 0, highpass: 3 });
    expect(s.virtuals.at(-1)!.com!.highpass).toBe(3);
  });

  it("rotation belongs to the calibration: asked of the server, then the map is computed again", async () => {
    const s = await boot();
    v.setQuantity("x"); com(s);
    v.useFit();
    v.useFit(180);
    expect(s.calibs).toEqual([{ rotation_deg: 100 }, { rotation_deg: -80 }]);   // flip not determined: left as it is
    const n = s.virtuals.length;
    s.h.calib({ op: "calib", rid: 9, calib: { ...CALIB, rotation_deg: -80, inv_nm_per_px: 0.2 } });
    expect(v.calib!.rotation_deg).toBe(-80);
    expect(v.units).toContain("1/nm");
    expect(s.virtuals).toHaveLength(n + 1);
    await v.openDataset("b"); await v.openDataset("a");
    expect(v.calib!.rotation_deg).toBe(-80);                // kept for the session
    expect(v.quantity).toBe("sum");
  });

  it("a calibration changed elsewhere, or lost with the server, arrives; the map looked at stays", async () => {
    const s = await boot();
    s.live();
    v.setQuantity("x"); com(s);
    await v.selectLayer("total");
    const n = s.virtuals.length;
    s.h.calib({ op: "calib", rid: null, calib: { ...CALIB, scan_step: 3 } });
    expect([v.calib!.scan_step, s.virtuals.length]).toEqual([3, n + 1]);
    com(s);
    expect(v.mapLayer).toBe("total");
    s.h.status({ state: "live", server: { op: "hello", protocol: 1, version: "x", calib: CALIB } });
    expect(v.calib!.scan_step).toBe(CALIB.scan_step);
    const m = s.virtuals.length;
    s.h.calib({ op: "calib", rid: null, calib: { ...CALIB } });
    expect(s.virtuals).toHaveLength(m);                     // the same values: nothing to do
  });

  it("CoM and calibration chosen before the mean pattern has arrived are kept", async () => {
    auto = { frames: null, fit: { ok: true, centre: [1, 1], radius: 1 }, detectors: [BF] };
    holdDetector = deferred();
    hash = { ds: "b" };
    v = new Viewer(deps());
    const opening = v.boot();
    await settle();
    const s = FakeSocket.last();
    v.setQuantity("icom");
    holdDetector.resolve();
    await opening;
    expect([v.tool, s.virtuals.length]).toEqual(["none", 1]);
    v.setQuantity("sum");
    expect(s.virtuals).toHaveLength(1);
  });

  it("back from a CoM map to the sum: the preset it replaced", async () => {
    auto = { frames: null, fit: { ok: false, reason: "" }, detectors: [BF] };
    const s = await boot({ ds: "b" });
    expect(v.tool).toBe("preset:0");
    v.setQuantity("x");
    v.setQuantity("sum");
    expect([v.tool, s.virtuals.at(-1)!.dets]).toEqual(["preset:0", [BF.det]]);
  });

  it("a preview that fails leaves the finished map; none is asked for while the exact one is computed", async () => {
    const s = await boot({ ds: "b" });
    v.setQuantity("x"); com(s);
    v.setCom({ descan: false });
    v.setCom({ highpass: 2 }, false);
    expect(s.previews).toHaveLength(0);
    com(s);
    v.setCom({ highpass: 3 }, false);
    s.h.error({ op: "error", rid: s.previews.at(-1)!.rid, message: "no live previews" });
    expect([v.mapLayer, v.live!.state, v.virt]).toEqual([VIRTUAL_LIVE, "exact", null]);
  });

  it("rows of one kind of map are not filled up with another", async () => {
    const s = await boot();
    v.setQuantity("x"); com(s);
    v.setRotation({ rotation_deg: 1 }, false); com(s, {}, true);
    v.setQuantity("y");
    expect(v.virt!.over).toBe(false);
  });

  it("a kept map keeps its colormap and unit; after a reconnect it is computed again", async () => {
    const s = await boot();
    s.live();
    v.setQuantity("x"); com(s);
    v.keep();
    s.h.kept({ op: "kept", rid: s.virtuals.at(-1)!.rid + 1, layers: ["k1"], names: ["CoM x"], display: [DISPLAY] });
    expect(v.layerMeta).toEqual({ id: "k1", name: "CoM x", group: "virtual", cmap: "RdBu_r", symmetric: true, unit: "mrad" });
    v.setQuantity("y"); com(s);
    s.h.status({ state: "retrying" });
    s.live();
    expect(s.virtuals.at(-1)!.com!.maps).toEqual(["y"]);
  });
});

describe("calibration tool", () => {
  it("a circle on the disk and the semi-angle give centre and pixel size", async () => {
    auto = { frames: null, fit: { ok: true, centre: [1.4, 1.6], radius: 1 }, detectors: [BF] };
    const s = await boot({ ds: "b" });
    v.setTool("ring");
    v.openCalib(true);
    expect([v.tool, v.cal!.circle]).toEqual(["none", { cy: 1.4, cx: 1.6, r: 1 }]);
    v.vdDown(P(2.1, 1.9)); v.vdMove(P(2.6, 2.4)); v.vdUp(P(2.6, 2.4));        // inside: move
    expect(v.cal!.circle.cy).toBeCloseTo(1.9); expect(v.cal!.circle.cx).toBeCloseTo(2.1);
    v.views.dp = { flush() {}, fit() {}, viewInfo: () => ({ scale: 1, px: (n: number) => n / 40, width: 4, height: 4, visible: { x0: 0, y0: 0, x1: 8, y1: 8 } }) };
    v.vdDown(P(3.6, 2.4)); v.vdUp(P(4.6, 2.4));                               // its edge: resize
    expect(v.cal!.circle.r).toBeCloseTo(2);
    v.cal!.ht = 200;
    v.applyCalib();
    expect(s.calibs.pop()).toEqual({ centre: [1.9, 2.1], ht_kv: 200, scan_step: null });     // no semi-angle: size not touched
    v.cal!.semi = 20;
    v.applyCalib();
    expect(s.calibs).toEqual([{ centre: [1.9, 2.1], ht_kv: 200, scan_step: null, k_per_px: 10, k_unit: "mrad" }]);
    s.h.calib({ op: "calib", rid: 1, calib: { ...B.calib, centre: [1.9, 2.1], k_per_px: 10, mrad_per_px: 10, ht_kv: 200 } });
    expect([v.kUnit, v.centre]).toEqual(["mrad", [1.9, 2.1]]);
    v.setTool("disk");
    expect(v.cal).toBeNull();
  });

  it("a pixel size in 1/nm survives a new voltage", () => {
    const c = { ...CALIB, k_per_px: 0.1, k_unit: "1/nm" as const, ht_kv: 200, mrad_per_px: 0.2508, inv_nm_per_px: 0.1 };
    const t = new CalibTool(c, { ok: true, centre: [3, 4], radius: 10 }, [64, 64]);
    t.ht = 300;
    expect(t.values()).not.toHaveProperty("k_per_px");
    t.circle.r = 12;
    expect(t.values()).toMatchObject({ k_unit: "mrad" });
  });

  it("the TOML to copy holds what is known", () => {
    expect(calibToml({ ...B.calib, source: { centre: null } })).toBe("[calib]\n");
    expect(calibToml({ ...CALIB, rotation_deg: -80, flip: false }))
      .toBe('[calib]\ncentre = [3, 4]\nk_per_px = 0.5\nk_unit = "mrad"\nht_kv = 20\nscan_step = 1\nscan_unit = "nm"\nrotation_deg = -80\nflip = false\n');
    expect([turned(100, 180), turned(-80, 180), turned(0, 180), turned(180, 0)]).toEqual([-80, 100, 180, 180]);
  });
});

describe("measuring", () => {
  const near = { flush() {}, fit() {}, viewInfo: () => ({ scale: 1, px: (n: number) => n / 8, width: 8, height: 8, visible: { x0: 0, y0: 0, x1: 8, y1: 8 } }) };

  it("radial profile of the pattern shown; its marks are the ring", async () => {
    const s = await boot();
    v.m.setProfile("radial");
    expect(v.m.curves[0].curve.y[2]).toBe(100);
    v.setTool("ring");
    const n = s.virtuals.length;
    v.setRadius(1, 6, false);
    v.setRadius(0, 9, true);                                 // never beyond the outer one
    expect(v.det).toMatchObject({ r0: 5.5, r1: 6 });
    expect([s.previews.length, s.virtuals.length]).toEqual([1, n + 1]);
    expect(v.m.axis).toEqual({ per: 0.5, unit: "mrad" });
  });

  it("a line on either view: drawn, its ends moved, a true length calibrates", async () => {
    const s = await boot();
    v.views.map = v.views.dp = near;
    v.m.setProfile("map");
    v.rsDown(P(2, 3)); v.rsMove(P(5, 3)); v.rsUp(P(12, 3));
    expect(v.m.line.map).toEqual({ y0: 3, x0: 2, y1: 3, x1: 12 });
    expect([v.m.lineText, v.m.curves[0].curve.y.length]).toEqual(["10 nm (10.0 px) · 0.0°", 11]);
    v.rsDown(P(12.5, 3)); v.rsUp(P(2, 13));
    expect(v.m.lineText).toContain("90.0°");
    v.m.known(5);
    v.m.setProfile("dp");
    v.vdDown(P(4, 4)); v.vdUp(P(4, 8));
    v.m.known(2);                                            // d = 2 Å: 5 1/nm over 4 px
    expect(s.calibs).toEqual([{ scan_step: 0.5 }, { k_per_px: 1.25, k_unit: "1/nm" }]);
    expect(s.virtuals).toHaveLength(0);
    v.setTool("ring");
    expect(v.m.profile).toBe("off");                         // the pointer draws detectors again
    v.m.setProfile("map");
    v.setMode("roi");
    expect(v.m.profile).toBe("off");
  });

  it("pinned pattern: B, and the difference per frame", async () => {
    const s = await boot();
    s.live();
    v.rsHover(P(3, 3)); s.answer(8);
    v.m.pin();
    v.rsHover(P(4, 3)); s.answer(2);
    expect(v.m.shown).toBe(v.dp);
    v.m.next();
    expect(v.m.shown!.image.data[0]).toBe(8);
    v.setSource("max"); s.answer(3);
    expect([v.m.comparable, exportSubject(v, "dp", null)!.name]).toEqual([false, "a_dp_y3_x3"]);   // B is still what it was
    v.m.next();
    expect([v.m.view, v.m.shown]).toEqual(["a", v.dp]);                          // a sum and a maximum: no difference
    v.setSource("all"); s.answer(2);
    expect(v.m.shown!.image.data[0]).toBe(-6);
    expect(v.dpDisplay).toMatchObject({ cmap: "RdBu_r", scale: "linear" });
    expect(v.dpDisplay.vmax).toBeCloseTo(6); expect(v.dpDisplay.vmin).toBeCloseTo(-6);
    await v.openDataset("b");
    expect([v.m.ref, v.m.show]).toEqual([null, "a"]);
  });

  it("limits set by hand stay for every pattern, until percentiles are asked for", async () => {
    const s = await boot();
    v.setDpDisplay({ fixed: { vmin: 1, vmax: 7 } });
    v.rsHover(P(3, 3)); s.answer(500);
    expect([v.dpDisplay.vmin, v.dpDisplay.vmax]).toEqual([1, 7]);
    v.setDpDisplay({ maxPct: 100 });
    expect(v.dpDisplay.vmax).toBeGreaterThan(400);
  });

  it("spectrum: read out as frequency, no selection while it is shown", async () => {
    const s = await boot();
    v.m.fft = true;
    expect(v.m.spec!.width).toBe(32);
    v.rsHover(P(16 + 8.5, 16.5));
    expect(v.rsReadout).toContain("period 4 nm");
    v.rsClick(P(3, 3)); v.rsDown(P(3, 3));
    expect([v.sel, s.reqs.length]).toEqual([null, 0]);
  });
});

describe("positions by value", () => {
  it("the pattern of every position within a range of the map; a new map starts anew", async () => {
    const s = await boot();
    v.mapImage!.data.set([5, 6, 7], 31);                     // row 1, columns 1 to 3, elsewhere -1
    v.setMode("range");
    v.setPick(6.5, 5.5);
    expect(v.pick).toMatchObject({ lo: 5.5, hi: 6.5, n: 1, rect: { y0: 1, y1: 2, x0: 2, x1: 3 } });
    expect(s.reqs.at(-1)).toEqual({ rect: { y0: 1, y1: 2, x0: 2, x1: 3 }, poses: null, inpaint: true, mask: "gA==" });
    s.answer();
    expect(v.position.where).toBe("1 position with εxx 5.5 to 6.5");
    v.setSource("max");
    expect(s.reqs.at(-1)).toMatchObject({ reduce: "max", mask: "gA==" });
    s.answer();
    expect(exportSubject(v, "dp", null)!.name).toBe("a_dp_xx_in_range_max");
    expect(command(v, "dp")).toBe("stemview dp CONFIG --where 'exx' 5.5 6.5 --max --dataset 'a' -o dp.npy");
    v.setPick(100, 200);
    expect(v.pick!.n).toBe(0);
    expect(s.reqs.at(-1)!.rect).toEqual({ y0: 0, y1: 20, x0: 0, x1: 30 });      // nothing picked: the whole scan again
    s.answer();
    expect(v.position.where).toBe("whole scan");
    await v.selectLayer("total");
    expect(v.pick!.layer).toBe("total");
    const n = s.cancelledDp;
    v.setMode("point");
    expect([v.pick, s.cancelledDp]).toEqual([null, n + 1]);
  });

  it("limits belong to a kind of map; a kept map takes them along", async () => {
    const s = await boot();
    s.live();
    v.setTool("ring");
    s.virtual(s.virtuals.at(-1)!.rid, "final");
    v.setMode("range");
    v.setPick(0, 1000);
    v.keep();
    s.answerKeep("k1", "virtual: det");
    expect(v.pick).toMatchObject({ layer: "k1", lo: 0, hi: 1000 });
    s.answer();
    expect(command(v, "dp")).toBeNull();                    // the command line does not know kept maps
    v.setQuantity("x");
    s.h.virtual({ hdr: { op: "virtual", rid: s.virtuals.at(-1)!.rid, k: 1, done: 20, total: 20, final: true, shape: [20, 30], ranges: [[0, 1]],
                         com: { maps: ["x"], region: "", pose: 0, rotation_deg: 0, flip: false, bad: { hot: 0, dead: 0 }, fit: null } },
                  images: [Float32Array.from({ length: 600 }, (_, i) => i / 600)] });
    expect(v.pick!.of).toBe("CoM x");
    expect(v.pick!.hi).toBeLessThan(1);
  });

  it("maximum: of the ROI, or of the whole scan", async () => {
    const s = await boot();
    v.setSource("max");
    expect(s.reqs.at(-1)).toEqual({ rect: { y0: 0, y1: 20, x0: 0, x1: 30 }, poses: null, inpaint: true, reduce: "max" });
    v.rsHover(P(3, 4));
    expect(s.reqs.at(-1)).toMatchObject({ rect: rect(4, 3), reduce: "max" });
  });
});

describe("combined detectors", () => {
  it("shapes are added and subtracted; off clears them; a segment stays with the ring", async () => {
    const s = await boot();
    v.setTool("ring");
    const ring = v.det!;
    v.addPart(-1);
    expect([v.det, v.whole]).toEqual([null, ring]);
    v.setTool("disk");
    v.vdDown(P(4, 4)); v.vdUp(P(6, 4));
    expect(s.virtuals.at(-1)!.dets).toEqual([{ kind: "combine", parts: [{ det: ring, weight: 1 }, { det: v.det, weight: -1 }] }]);
    v.removePart(0);
    expect([v.whole, v.sign]).toEqual([v.det, 1]);           // nothing is left to subtract it from
    v.setTool("none");
    expect(v.whole).toBeNull();
    v.setTool("ring");
    v.setSegment({ a0: -45, a1: 45 });
    v.vdDown(P(5, 3)); v.vdUp(P(7, 3));
    expect(v.det).toMatchObject({ a0: -45, a1: 45 });
    v.setSegment({ a0: 0, a1: 360 });
    expect(v.det).not.toHaveProperty("a0");
    v.addPart(-1);
    v.removePart(0);
    expect([v.sign, v.tool, v.whole]).toEqual([1, "none", null]);
  });

  it("every ring around the centre moves with it; a changed preset is a ring of its own", async () => {
    auto = { frames: null, fit: { ok: false, reason: "" }, detectors: [{ name: "ADF", det: { kind: "ring", cy: 3, cx: 4, r0: 1, r1: 2 } }] };
    const s = await boot();
    v.setTool("ring"); v.addPart(1);
    v.setTool("preset:1");
    v.setRadius(1, 3, true);
    expect(v.tool).toBe("ring");
    s.h.calib({ op: "calib", rid: null, calib: { ...CALIB, centre: [2, 2] } });
    expect(s.virtuals.at(-1)!.dets[0]).toMatchObject({ parts: [{ det: { cy: 2, cx: 2 } }, { det: { cy: 2, cx: 2, r1: 3 } }] });
  });
});

describe("the whole view in the URL, and as a command", () => {
  it("detector, displays and source come back; the named layer stays on top", async () => {
    const s = await boot();
    v.setTool("ring");
    v.addPart(-1);
    v.setTool("disk");
    v.vdDown(P(4, 4)); v.vdUp(P(6, 4));
    const whole = v.whole;
    s.virtual(s.virtuals.at(-1)!.rid, "final");
    await v.selectLayer("total");
    v.setLayerDisp({ cmap: "magma", vmax: 4 });
    v.setDpDisplay({ scale: "sqrt", maxPct: 99 });
    v.setSource("p1");
    v.rsClick(P(3, 4));
    const url = hash, t = await boot({ ...url });
    expect(t.virtuals.at(-1)!.dets).toEqual([whole]);
    expect([v.tool, v.sign, v.dpSource, v.dpScale, v.maxPct, v.locked]).toEqual(["disk", -1, "p1", "sqrt", 99, true]);
    t.virtual(t.virtuals.at(-1)!.rid, "final");
    expect(v.mapLayer).toBe("total");
    expect(v.mapDisplay).toMatchObject({ cmap: "magma", vmax: 4 });
    expect(hash).toEqual(url);
  });

  it("the map on screen is the one a reload shows; what was switched off is gone", async () => {
    const s = await boot();
    v.setTool("ring");
    s.virtual(s.virtuals.at(-1)!.rid, "final");
    expect([hash.layer, hash.det?.kind]).toEqual([undefined, "ring"]);
    v.setSource("max");
    expect(hash.src).toBe("max");
    v.setSource("all"); v.setTool("none"); v.setQuantity("x"); v.setQuantity("sum");
    expect([hash.src, hash.det, hash.com]).toEqual([undefined, undefined, undefined]);
  });

  it("presets come back as presets; only the one that comes by itself is left out", async () => {
    const ADF = { name: "ADF", det: { kind: "ring" as const, cy: 1.5, cx: 1.5, r0: 1, r1: 2 } };
    auto = { frames: null, fit: { ok: false, reason: "" }, detectors: [BF, ADF] };
    await boot({ ds: "b" });
    expect(hash.det).toBeUndefined();
    v.setTool("preset:1");
    const s = await boot({ ...hash });
    expect([v.tool, s.virtuals.length, s.virtuals[0].dets]).toEqual(["preset:1", 1, [ADF.det]]);
    await boot({ det: A.detectors[0].det });
    expect(v.tool).toBe("preset:0");
  });

  it("a locked position with the maximum is not replaced by the mean pattern; another dataset's detector is dropped", async () => {
    let s = await boot({ ds: "a", src: "max", y: 5, x: 6 });
    expect(s.reqs.at(-1)).toMatchObject({ rect: rect(5, 6), reduce: "max" });
    s = await boot({ ds: "gone", src: "max", det: { kind: "disk", r1: 3 }, y: 1, x: 2 });
    expect([v.dpSource, v.det, s.virtuals.length, v.sel]).toEqual(["all", null, 0, rect(1, 2)]);
  });

  it("a CoM map comes back with its options; an untouched view keeps a short URL", async () => {
    await boot();
    expect(Object.keys(hash).filter((k) => hash[k as keyof ViewHash] !== undefined)).toEqual(["ds", "k", "layer"]);
    v.setQuantity("icom");
    v.setCom({ highpass: 12 });
    const s = await boot({ ...hash });
    expect(s.virtuals.at(-1)!.com).toEqual({ maps: ["icom"], region: null, descan: true, highpass: 12, pose: 0 });
  });

  it("commands", async () => {
    const s = await boot();
    s.live();
    expect(command(v, "map")).toBe("stemview layer CONFIG 'exx' --dataset 'a' -o map.npy");
    expect(command(v, "dp")).toBe("stemview calibrate CONFIG --dataset 'a' -o dp.npy");
    v.setSource("p1"); v.setInpaint(false);
    v.rsClick(P(3, 4)); s.answer();
    expect(command(v, "dp")).toBe("stemview dp CONFIG --y 4 --x 3 --pose 1 --no-inpaint --dataset 'a' -o dp.npy");
    v.setTool("preset:0");
    s.virtual(s.virtuals.at(-1)!.rid, "final");
    expect(command(v, "map")).toBe(`stemview virtual CONFIG --det '${JSON.stringify(v.det)}' --no-inpaint --dataset 'a' -o map.npy`);
  });
});

describe("shortcuts", () => {
  it("one table: arrows / Shift+arrows move, Esc unlocks, ? / p / t toggle", async () => {
    await boot();
    const reg = createShortcuts(null), ui = { help: vi.fn(), perf: vi.fn(), theme: vi.fn() };
    reg.register(appShortcuts(v, ui));
    const key = (k: string, shift = false) =>
      reg.handle(new KeyboardEvent("keydown", { key: k, shiftKey: shift, cancelable: true }));
    expect(key("ArrowUp")).toBe(false);                           // no selection yet
    v.locked = true;
    v.setSel(rect(5, 5));
    expect(key("ArrowUp")).toBe(true);
    expect(v.sel).toEqual(rect(4, 5));
    key("ArrowRight", true);
    expect(v.sel).toEqual(rect(4, 15));
    key("Escape");
    expect(v.locked).toBe(false);
    key("?"); key("p"); key("t");
    expect([ui.help, ui.perf, ui.theme].map((f) => f.mock.calls.length)).toEqual([1, 1, 1]);
    key("r");
    expect(v.mode).toBe("roi");
    key("m"); key("k");
    expect([v.showMask, v.showAxes]).toEqual([true, true]);
    const ids = reg.list().map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
  });
});
