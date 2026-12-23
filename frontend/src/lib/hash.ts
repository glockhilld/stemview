// View state in the URL hash: #ds=..&layer=..&k=..&y=..&x=..&h=..&w=.. and, where they differ from the defaults, the
// detector (det), the CoM map (com), the displays (map, dp) as JSON and the DP source (src). Written with
// history.replaceState (no navigation, no hashchange, no history entries); unknown keys and malformed values
// are ignored when reading.

import type { HashModule, ViewHash } from "./contracts";
import type { KUnit } from "./protocol";

const K_UNITS: readonly KUnit[] = ["px", "mrad", "1/nm"];
const KEYS = ["ds", "layer", "k", "y", "x", "h", "w", "src", "det", "com", "map", "dp"] as const;
const DETECTORS = ["ring", "disk", "rect", "spots", "combine"], SCALES = ["log", "sqrt", "linear"];

/** A JSON value that passes `ok`, else undefined (the server checks detectors in detail). */
function json<T>(s: string | null, ok: (v: any) => boolean): T | undefined {
  try {
    const v = s == null ? null : JSON.parse(s);
    return v != null && ok(v) ? (v as T) : undefined;
  } catch { return undefined; }
}
const numbers = (...v: unknown[]) => v.every((x) => typeof x === "number" && Number.isFinite(x));

/** A non-negative integer written as plain digits ("07" is fine; "1e2", "-1", "1.5", " 3", "" are not). */
function int(s: string | null, min: number): number | undefined {
  if (s == null || !/^\d{1,15}$/.test(s)) return undefined;
  const v = Number(s);
  return v >= min ? v : undefined;
}

/** Parses a hash string (with or without the leading "#"). */
export function parseHash(hash: string): ViewHash {
  const p = new URLSearchParams(hash.replace(/^#/, ""));
  const v: ViewHash = {};
  const ds = p.get("ds"), layer = p.get("layer"), k = p.get("k");
  if (ds) v.ds = ds;
  if (layer) v.layer = layer;
  if (k && (K_UNITS as readonly string[]).includes(k)) v.k = k as KUnit;
  const y = int(p.get("y"), 0), x = int(p.get("x"), 0), h = int(p.get("h"), 1), w = int(p.get("w"), 1);
  if (y !== undefined) v.y = y;
  if (x !== undefined) v.x = x;
  if (h !== undefined) v.h = h;
  if (w !== undefined) v.w = w;
  const src = p.get("src");
  if (src && /^(p\d+|pacbed|max)$/.test(src)) v.src = src;
  const det = json<ViewHash["det"]>(p.get("det"), (d) => DETECTORS.includes(d.kind));
  const com = json<ViewHash["com"]>(p.get("com"), (c) => Array.isArray(c.maps) && typeof c.maps[0] === "string");
  const map = json<ViewHash["map"]>(p.get("map"), (m) => Array.isArray(m) && typeof m[0] === "string" && numbers(m[1], m[2]));
  const dp = json<ViewHash["dp"]>(p.get("dp"), (d) => Array.isArray(d) && SCALES.includes(d[0]) && typeof d[1] === "string" && numbers(d[2], d[3]));
  return Object.assign(v, det && { det }, com && { com }, map && { map }, dp && { dp });
}

/** The hash for a view state, keys in a fixed order, undefined (and empty) values omitted; "" when empty. */
export function formatHash(v: ViewHash): string {
  const p = new URLSearchParams();
  for (const key of KEYS) {
    const val = v[key];
    if (val === undefined || val === null || val === "") continue;
    if (typeof val === "number" && !Number.isFinite(val)) continue;
    p.set(key, typeof val === "object" ? JSON.stringify(val, (_, x) => (typeof x === "number" ? +x.toPrecision(6) : x)) : String(val));
  }
  const s = p.toString();
  return s ? "#" + s : "";
}

/** URL of this page showing dataset `ds` (k unit `k`), for a new window or tab: same origin and path, no other
 *  view state. */
export function datasetUrl(loc: { origin: string; pathname: string }, ds: string, k?: KUnit): string {
  return loc.origin + loc.pathname + formatHash({ ds, k });
}

export function readHash(): ViewHash {
  return parseHash(location.hash);
}

export function writeHash(v: ViewHash): void {
  const h = formatHash(v);
  if (h === location.hash || (h === "" && !location.hash)) return;
  history.replaceState(history.state, "", h || location.pathname + location.search);
}

export const hashModule: HashModule = { readHash, writeHash };
