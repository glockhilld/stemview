// Wire types of protocol v1 (docs/protocol-v1.md). Keep in sync with the server; no logic here.

export const PROTOCOL = 1;
export const API = "/api/v1";
export const CLOSE_PROTOCOL = 4001;          // the server closes with this code on a protocol mismatch

export type KUnit = "px" | "mrad" | "1/nm";
export type Style = "fg" | "primary" | "secondary" | "muted" | "accent" | "warn";
export type Key = number | string;

export interface ServerInfo {
  name: string;
  version: string;
  protocol: number;
  readers: string[];
  plugins: string[];
}

export interface Calib {
  centre: [number, number];                  // (cy, cx) detector px
  k_per_px: number;
  k_unit: "mrad" | "1/nm";
  ht_kv: number | null;
  mrad_per_px: number;                       // 0 = not available
  inv_nm_per_px: number;                     // 0 = not available
  scan_step: number;
  scan_unit: string;
  rotation_deg?: number | null;              // detector axes -> scan axes, from x towards y; null = unknown
  flip?: boolean | null;                     // the detector's y axis is mirrored (before the rotation)
  source?: Partial<Record<"centre" | "k_per_px" | "ht_kv" | "scan_step" | "rotation_deg" | "flip",
    "config" | "file" | "session" | null>>;                                          // null = unknown
}
/** Keys of [calib] for {"op": "calib"}; null = unknown again. */
export type CalibValues = { [K in "centre" | "k_per_px" | "k_unit" | "ht_kv" | "scan_step" | "scan_unit" | "rotation_deg" | "flip"]?: Calib[K] | null };

export interface LayerInfo {
  id: string;
  name: string;
  group: string;
  cmap: string;
  symmetric: boolean;
  unit: string;
}

export interface OverlayGroup { id: string; visible: boolean }

export type Detector =
  | { kind: "ring"; cy?: number; cx?: number; r0?: number; r1: number; a0?: number; a1?: number }   // a0 to a1: a segment, degrees
  | { kind: "disk"; cy?: number; cx?: number; r1: number }
  | { kind: "rect"; y0: number; y1: number; x0: number; x1: number }
  | { kind: "spots"; points: [number, number][]; r: number }
  | { kind: "combine"; parts: DetectorPart[] };
export interface DetectorPart { det: Exclude<Detector, { kind: "combine" }>; weight: number }

/** Maps made from the centre of mass of the pattern (docs/protocol-v1.md, "Centre of mass"). */
export type ComMap = "x" | "y" | "magnitude" | "direction" | "icom" | "dcom";
export interface ComRequest {
  maps: ComMap[];
  region?: Detector | null;                  // null: a little more than the bright-field disk
  pose?: number;
  rotation_deg?: number | null;              // null: calib.rotation_deg
  flip?: boolean | null;                     // null: calib.flip
  descan?: boolean;
  highpass?: number;                         // scan px, 0 = off
}
/** The rotation that makes the CoM field curl-free; flip null: both fit. */
export type RotationFit =
  | { ok: true; rotation_deg: number; flip: boolean | null; quality: number }
  | { ok: false; reason: string };
/** What was done for a CoM map. */
export interface ComInfo {
  maps: ComMap[];
  region: string;
  pose: number;
  rotation_deg: number | null;
  flip: boolean | null;
  bad: { hot: number; dead: number };        // pixels left out
  fit: RotationFit | null;                   // null in a coarse preview
}

export interface DetectorPreset { name: string; det: Detector }

export interface DatasetMeta {
  id: string;
  name: string;
  shape: [number, number];                   // grid (ny, nx)
  grid: [number, number, number, number];    // (y0, y1, x0, x1) in pose-0 scan coordinates
  sig: [number, number];                     // detector (sy, sx)
  n_poses: number;
  inpaint: boolean;
  calib: Calib;
  layers: LayerInfo[];
  overlay_groups: OverlayGroup[];
  detectors: DetectorPreset[];
  plugins: { id: string; type: string }[];
  preview: boolean;                          // virtual requests with `preview` are answered (live while dragging)
  scan_from?: string | null;                 // a frame stack: what its scan shape comes from ("assumed square", ...)
}

/** Bright-field disk fitted to the mean pattern (/detector, header X-Fit), or why there is none. */
export type DiskFit =
  | { ok: true; centre: [number, number]; radius: number }
  | { ok: false; reason: string };

interface PrimBase { group: string; style: Style; key?: Key; cy: number | null; cx: number | null }
export interface CirclePrim extends PrimBase { kind: "circle"; r: number | null; dash: boolean }
export interface MarkerPrim extends PrimBase { kind: "marker"; shape: "plus" | "cross" | "dot" }
export interface VectorPrim extends PrimBase { kind: "vector"; dy: number | null; dx: number | null }
export interface LabelPrim extends PrimBase { kind: "label"; text: string }
export type Prim = CirclePrim | MarkerPrim | VectorPrim | LabelPrim;

export type Cell = number | string | null;

export interface KvRow {
  label: string;
  value: Cell;
  unit: string;
  digits: number;
  signed: boolean;
  warn: boolean;
  sigma?: number | null;
}
export interface KvTable { kind: "kv"; title: string; rows: KvRow[]; note: string | null }

export interface Column { name: string; unit: string; digits: number }
export interface Row { key: Key | null; cells: Cell[]; style: "muted" | null; warn: number[] }
export interface GridTable {
  kind: "table";
  title: string;
  key_label: string | null;
  columns: Column[];
  rows: Row[];
  note: string | null;
}
export type Table = KvTable | GridTable;

export interface Result { prims: Prim[]; tables: Table[] }

// ------------------------------------------------------------------ WebSocket
export interface Rect { y0: number; y1: number; x0: number; x1: number }   // grid, end-exclusive

export interface DpRequest extends Rect {
  op: "dp";
  rid: number;
  poses: number[] | null;
  inpaint: boolean;
  reduce?: "sum" | "max";
  mask?: string;
}

export interface VirtualRequest {
  op: "virtual";
  rid: number;
  det?: Detector;
  dets?: Detector[];
  com?: ComRequest;                          // instead of det / dets
  inpaint: boolean;
  preview?: boolean;                         // a coarse grid, fast enough to follow a drag
  keep?: boolean;                            // false: no session layer (default: one per image)
}

export interface DpHeader extends Rect {
  op: "dp";
  rid: number;
  n: number;
  total: number;
  max: number;
  ms: number;
  enc: "sparse" | "dense";
  nnz?: number;
  dtype?: "f4" | "u2";                       // pixel values: float32, or uint16 for clients that accept it (hello)
  result: Result | null;
}

/** How a computed map is shown; range: fixed limits (angles), else from the values. */
export interface MapDisplay { cmap: string; symmetric: boolean; unit: string; range: [number, number] | null }

export interface VirtualHeader {
  op: "virtual";
  rid: number;
  k: number;
  done: number;
  total: number;
  final: boolean;
  shape: [number, number];
  ranges: [number, number][];
  layers?: string[];
  names?: string[];
  display?: MapDisplay[];                    // per image
  com?: ComInfo;
  seconds?: number;
  preview?: boolean;
  step?: number;                             // preview: every step-th row and column, ceil(n / step) values each
}

/** Answer to {"op": "keep"}: the last finished virtual images are session layers now. */
export interface KeptHeader { op: "kept"; rid: number; layers: string[]; names: string[]; display?: MapDisplay[] }
/** The calibration of the dataset from now on: the answer to {"op": "calib"}, or (rid null) another client changed it. */
export interface CalibHeader { op: "calib"; rid: number | null; calib: Calib }
export interface DroppedHeader { op: "dropped"; rid: number; layer: string }

export interface HelloHeader { op: "hello"; protocol: number; version: string; accept?: string[]; calib?: Calib }
/** DP value types this client decodes besides f4 (announced in hello). */
export const DP_ACCEPT = ["u2"];
export interface ErrorHeader { op: "error"; rid: number | null; message: string }
export type ServerHeader = DpHeader | VirtualHeader | HelloHeader | ErrorHeader | KeptHeader | DroppedHeader | CalibHeader;
