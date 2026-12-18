// Text of info-table values: a port of the M2 client's kvValue / cellText / colHead (src/stemview/static/app.js).
// Returns plain text; InfoTables.svelte escapes it through text interpolation.

import type { Calib, Cell, Column, KUnit, KvRow } from "../protocol";
import { conv } from "../units";

/** kv value cell: "—" (muted) for null, text with its unit, or number ± sigma in the (converted) unit. */
export function kvValue(r: KvRow, c: Calib, k: KUnit): { text: string; cls: "" | "hi" | "muted" } {
  if (r.value == null) return { text: "—", cls: "muted" };
  const cls = r.warn ? "hi" : "";
  if (typeof r.value !== "number")                                  // text: printed as is, with its unit
    return { text: `${r.value}${r.unit && r.unit !== "k" ? " " + r.unit : ""}`, cls };
  const [f, u, d] = conv(r.unit, r.digits ?? 2, c, k);
  const s = (r.signed && r.value > 0 ? "+" : "") + (r.value * f).toFixed(d) +
    (r.sigma != null ? ` ± ${(r.sigma * f).toFixed(d)}` : "") + (u ? " " + u : "");
  return { text: s, cls };
}

/** Table cell: empty for null, text as is, numbers with the column's (converted) decimals. */
export function cellText(v: Cell, col: Column | undefined, c: Calib, k: KUnit): string {
  if (v == null) return "";
  if (typeof v !== "number") return String(v);
  const [f, , d] = conv(col?.unit as string, col?.digits ?? 2, c, k);
  return (v * f).toFixed(d);
}

/** Column header: name and (converted) unit. */
export function colHead(col: Column, c: Calib, k: KUnit): string {
  const [, u] = conv(col.unit, col.digits, c, k);
  return u ? `${col.name} ${u}` : col.name;
}
