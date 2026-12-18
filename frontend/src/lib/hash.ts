// View state in the URL hash: #ds=..&layer=..&k=..&y=..&x=..&h=..&w=.. (the M2 client's keys). Written with
// history.replaceState (no navigation, no hashchange, no history entries); unknown keys and malformed values
// are ignored when reading.

import type { HashModule, ViewHash } from "./contracts";
import type { KUnit } from "./protocol";

const K_UNITS: readonly KUnit[] = ["px", "mrad", "1/nm"];
const KEYS = ["ds", "layer", "k", "y", "x", "h", "w"] as const;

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
  return v;
}

/** The hash for a view state, keys in a fixed order, undefined (and empty) values omitted; "" when empty. */
export function formatHash(v: ViewHash): string {
  const p = new URLSearchParams();
  for (const key of KEYS) {
    const val = v[key];
    if (val === undefined || val === null || val === "") continue;
    if (typeof val === "number" && !Number.isFinite(val)) continue;
    p.set(key, String(val));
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
