// Interfaces between the client's modules (docs/frontend.md). Each module named here has exactly these exported
// names and signatures; App and the panels only use what is declared here.

import type {
  DatasetMeta, Detector, DpHeader, ErrorHeader, HelloHeader, Key, KUnit, LayerInfo, Prim, Rect, ServerInfo,
  Calib, CalibHeader, CalibValues, ComRequest, DetectorPreset, DiskFit, KeptHeader, VirtualHeader,
} from "./protocol";

// =================================================================== data layer (lib/*.ts)

/** Histogram of a float image. Counts data (no negative values) uses log-spaced bins over the finite
 *  non-zero values; data with negative values uses linear bins over [min, max]. */
export interface Histogram {
  bins: number;
  log: boolean;                 // log-spaced edges (all finite values >= 0)
  lo: number;                   // first edge: smallest finite non-zero value (log) / smallest finite value (linear)
  hi: number;                   // last edge: largest finite value
  counts: Uint32Array;          // (bins,) finite values, excluding zeros when log
  zeros: number;                // exact zeros (counted separately when log, else inside counts)
  nan: number;                  // non-finite values
  n: number;                    // finite values (zeros included)
}

/** lib/histogram.ts */
export interface HistogramModule {
  histogram(data: Float32Array, bins?: number): Histogram;
  /** p in [0, 100]. `nonzero`: over the finite non-zero values only (the DP "max %" rule), else over all finite
   *  values with zeros included (the DP "min %" rule). Interpolates inside a bin; error <= one bin width. */
  percentile(h: Histogram, p: number, nonzero?: boolean): number;
}

/** A decoded REST layer image (lib/api.ts). */
export interface LayerImage { data: Float32Array; width: number; height: number; range: [number, number]; hist: Histogram }

/** The mean pattern, the mask codes, and what the server made of them. */
export interface DetectorInfo {
  pacbed: Float32Array; mask: Uint8Array; hist: Histogram;
  frames: [number, number] | null;              // summed frames, frames in the scan; null: from the config
  fit: DiskFit;
  detectors: DetectorPreset[];                  // presets: BF, ABF, ADF, HAADF (from the disk), total
}

/** lib/api.ts — REST under API; errors throw Error with the HTTP status and body. */
export interface ApiModule {
  fetchInfo(): Promise<ServerInfo>;
  fetchDatasets(): Promise<DatasetMeta[]>;
  fetchLayer(ds: string, layer: string, signal?: AbortSignal): Promise<LayerImage>;
  fetchDetector(ds: string, sig: [number, number], signal?: AbortSignal): Promise<DetectorInfo>;
  fetchOverlay(ds: string, signal?: AbortSignal): Promise<Prim[]>;
}

export interface DpFrame {
  hdr: DpHeader;
  image: Float32Array;          // dense (sy*sx), decoded in the worker
  hist: Histogram;              // of `image`, computed in the worker
  cached: boolean;              // served from the client DP cache
  timing: { requested: number; received: number; decoded: number };   // performance.now() stamps
  query?: DpQuery;              // what was asked for
}

export interface VirtualFrame { hdr: VirtualHeader; images: Float32Array[] }   // k images of ny*nx (rows >= done: 0)

export type SocketState = "connecting" | "live" | "retrying" | "mismatch" | "closed";
export interface SocketStatus { state: SocketState; message?: string; server?: HelloHeader }

export interface DpQuery {
  rect: Rect; poses: number[] | null; inpaint: boolean;
  reduce?: "max";                                // per pixel the largest value of a frame instead of the sum
  mask?: string;                                 // positions of the rect to use, packed bits as base64 (lib/profile.ts packBits)
}

export interface SocketHandlers {
  status(s: SocketStatus): void;
  dp(f: DpFrame): void;                         // only the answer to the latest requestDp (or a cache hit)
  virtual(f: VirtualFrame): void;               // only frames of the latest requestVirtual / requestPreview
  kept(h: KeptHeader): void;                    // answer to keep()
  calib(h: CalibHeader): void;                  // answer to setCalib(), or another client's change
  error(e: ErrorHeader): void;
}

/** lib/socket.ts — one per open dataset. Sends hello on open; reconnects after 2 s unless closed or the server
 *  answered 4001 / a protocol-mismatch error (state "mismatch", no retry). Frames are decoded in a Worker. */
export interface DatasetSocketCtor {
  new (dataset: DatasetMeta, handlers: SocketHandlers, opts?: { cacheSize?: number }): DatasetSocket;
}
export interface DatasetSocket {
  /** Latest wins: at most one DP request in flight; a newer query replaces a pending one. A query found in the
   *  LRU cache (key: rect + poses + inpaint) is answered at once without the network. */
  requestDp(q: DpQuery): void;
  /** Low priority: fetched into the cache only while no requestDp is pending or in flight. Replaces the
   *  previous prefetch list. */
  prefetch(qs: DpQuery[]): void;
  /** Starts a virtual-image job (1-8 detectors, or CoM maps); returns its rid. A new job cancels the running one.
   *  No layer is made of the result until keep(). */
  requestVirtual(what: Detector[] | ComRequest, inpaint: boolean): number;
  /** A coarse image while something is dragged: one in flight, the newest waits (those between are skipped). */
  requestPreview(what: Detector[] | ComRequest, inpaint: boolean): number;
  /** Makes the finished virtual image a session layer (answer: handlers.kept) / removes such a layer. */
  keep(image: number): number;                  // image: rid of its request; an error comes back with the returned rid
  drop(layer: string): void;                    // (a layer that is gone already is no error)
  /** Changes the calibration of the dataset on the server, for this server session (answer: handlers.calib). */
  setCalib(values: CalibValues): void;
  cancelVirtual(): void;
  clearCache(): void;
  close(): void;                                // detaches handlers first: no callbacks after close()
}

/** lib/hash.ts — the URL hash (#ds=..&layer=..&k=..&y=..&x=..&h=..&w=.. and what differs from the defaults). */
export interface ViewHash {
  ds?: string; layer?: string; k?: KUnit; y?: number; x?: number; h?: number; w?: number;
  det?: Detector;                                // virtual detector, or region of a CoM map
  com?: ComRequest;                              // the CoM map (its region: det)
  map?: [cmap: string, lo: number, hi: number];  // display of the layer
  dp?: [scale: Scale, cmap: string, lo: number, hi: number, fixed: boolean];   // of the pattern: percentiles, or values if fixed
  src?: string;                                  // DP source other than all poses
}
export interface HashModule {
  readHash(): ViewHash;
  writeHash(v: ViewHash): void;                  // history.replaceState, no navigation, omits undefined
}

/** lib/units.ts — k units and number formatting. */
export interface UnitsModule {
  availableUnits(c: Calib): KUnit[];             // px always; mrad / 1/nm when their factor > 0
  defaultUnit(c: Calib, pref?: string | null): KUnit;   // pref if available, else mrad if available, else px
  kFactor(c: Calib, u: KUnit): number;           // detector px -> u (px: 1)
  kDigits(u: KUnit): number;                     // readout decimals: px 1, mrad 2, 1/nm 2
  /** Value in unit `unit` (table / kv unit, "k" = detector px length) -> [factor, printed unit, decimals]. */
  conv(unit: string, digits: number, c: Calib, k: KUnit): [number, string, number];
  fmt(v: number): string;                        // compact readout of an image value
}

/** lib/perf.ts — performance.mark based metrics with rolling stats (debug panel). */
export type Metric =
  | "dp.client"          // DP pipeline in the browser: hover -> request sent, frame received -> on screen
  | "dp.server"          // DpHeader.ms
  | "dp.network"         // round trip minus server minus client
  | "display.update"     // contrast / colormap change -> frame drawn
  | "virtual.live"       // detector dragged -> its preview on screen
  | "layer.switch"       // layer selected (cached) -> on screen
  | "frame";             // interval between drawn frames while zooming / panning
export interface MetricStats { last: number; p50: number; p95: number; n: number }
export interface PerfModule {
  record(m: Metric, ms: number): void;
  stats(): Record<Metric, MetricStats>;          // rolling window (last 200 samples per metric)
  subscribe(fn: () => void): () => void;         // called (throttled to 4 Hz) when stats change
  enabled: boolean;                              // debug panel open; recording is cheap either way
}

// =================================================================== image views (lib/gl/*)

export interface ImageData2D { data: Float32Array; width: number; height: number }
export type Scale = "linear" | "log" | "sqrt";
export interface Display { cmap: string; vmin: number; vmax: number; scale: Scale }

/** What overlay code needs: the overlay context is already transformed so that image pixel (i, j) covers
 *  [j, j+1] x [i, i+1]; px(n) converts n CSS pixels to image units (line widths, marker sizes). */
export interface ViewInfo {
  scale: number; px(n: number): number; width: number; height: number;
  visible: { x0: number; y0: number; x1: number; y1: number };                // the part of the image inside the view
}
export type OverlayFn = (ctx: CanvasRenderingContext2D, v: ViewInfo) => void;

/** Image coordinates (continuous) of a pointer event, `inside` = within the image. */
export interface PointerPos { x: number; y: number; inside: boolean }

/** Props of lib/gl/ImageView.svelte. Mouse: wheel = zoom at cursor, right / middle drag or shift+drag = pan,
 *  double click = fit; left-button events go to the callbacks. A new image of another size refits. */
export interface ImageViewProps {
  image: ImageData2D | null;
  display: Display;
  overlay?: OverlayFn;
  overlayVersion?: number;                       // bump to redraw the overlay only
  cursor?: string;                               // CSS cursor
  largest?: boolean;                             // zoomed out, a screen pixel shows the largest value under it (default: one)
  onhover?: (p: PointerPos | null) => void;     // null = left the view
  ondown?: (p: PointerPos, e: PointerEvent) => void;
  onmove?: (p: PointerPos, e: PointerEvent) => void;   // while the left button is down
  onup?: (p: PointerPos, e: PointerEvent) => void;
  onclick?: (p: PointerPos, e: MouseEvent) => void;    // a left click without drag
  ondrawn?: (ms: number) => void;                // after each drawn frame: time spent drawing
}
/** Methods exposed by ImageView via bind:this. */
export interface ImageViewApi { fit(): void; redraw(): void }

/** lib/gl/colormaps.ts */
export interface ColormapsModule {
  CMAPS: readonly string[];                      // gray, viridis, inferno, magma, RdBu_r, PiYG, hue (server's list)
  lut(name: string): Uint8Array;                 // 256 * 3 RGB
}

// =================================================================== UI and overlays (lib/ui, lib/overlay)

/** lib/overlay/draw.ts — overlay drawing; colours from OVERLAY_STYLE (theme-independent:
 *  overlays sit on dark images). */
export interface DrawModule {
  OVERLAY_STYLE: Record<string, string>;
  drawPrims(ctx: CanvasRenderingContext2D, v: ViewInfo, prims: Prim[],
            o: { visible: (group: string) => boolean; vectorScale: number; hoverKey: Key | null }): void;
  drawCentre(ctx: CanvasRenderingContext2D, v: ViewInfo, centre: [number, number]): void;
  drawKAxes(ctx: CanvasRenderingContext2D, v: ViewInfo,
            o: { centre: [number, number]; sig: [number, number]; factor: number; unit: string }): void;
  drawDetector(ctx: CanvasRenderingContext2D, v: ViewInfo, det: Detector | null): void;
  drawMask(ctx: CanvasRenderingContext2D, v: ViewInfo, mask: Uint8Array, sig: [number, number]): void;
  /** Real-space selection: a locked / hover pixel or ROI rectangle (grid coordinates). */
  drawSelection(ctx: CanvasRenderingContext2D, v: ViewInfo, sel: Rect | null,
                o: { locked: boolean; roi: boolean }): void;
  /** Keyed primitive under the pointer (rules in docs/protocol-v1.md), or null. */
  keyAt(prims: Prim[], p: { x: number; y: number }, v: ViewInfo, visible: (group: string) => boolean): Key | null;
}

/** lib/ui/shortcuts.ts — one table drives the key handler and the help panel. */
export interface Shortcut {
  id: string;
  keys: string[];                                // e.g. ["ArrowUp"], ["Shift+ArrowUp"], ["Escape"], ["?"]
  description: string;
  group: string;                                 // help panel section
  run(e: KeyboardEvent): void;
  when?(): boolean;
}
export interface ShortcutsModule {
  register(s: Shortcut[]): () => void;           // returns unregister
  list(): Shortcut[];
  /** Installs one keydown listener on window; ignores events from inputs, selects and textareas. */
  install(): () => void;
}

/** Props of lib/ui/InfoTables.svelte: renders Result.tables generically (kv rows with sigma / signed / digits /
 *  warn; table columns with unit -> header, "k" converted with the units module, warn cells, muted rows, notes).
 *  Rows with a key highlight when `hoverKey` matches and report hover through `onhoverkey`. */
export interface InfoTablesProps {
  tables: import("./protocol").Table[];
  calib: Calib;
  kUnit: KUnit;
  hoverKey: Key | null;
  onhoverkey?: (k: Key | null) => void;
}

export type { DatasetMeta, LayerInfo };
