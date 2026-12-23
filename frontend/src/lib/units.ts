// k units and number formatting.
// k is measured from the DP centre in the detector frame: kx -> right (columns), ky -> down (rows). Offered units:
// mrad / 1/nm when the dataset is calibrated for them, px always; default mrad when available.

import type { UnitsModule } from "./contracts";
import type { Calib, Detector, KUnit } from "./protocol";

/** Decimals of k readouts per unit. */
export const K_DIGITS: Record<KUnit, number> = { px: 1, mrad: 2, "1/nm": 2 };

/** Units offered for a dataset, in the order of the select (mrad, 1/nm, px). */
export function availableUnits(c: Calib): KUnit[] {
  const u: KUnit[] = [];
  if (c?.mrad_per_px > 0) u.push("mrad");
  if (c?.inv_nm_per_px > 0) u.push("1/nm");
  u.push("px");
  return u;
}

/** `pref` if available, else mrad if available, else px. */
export function defaultUnit(c: Calib, pref?: string | null): KUnit {
  const units = availableUnits(c);
  const want = [pref, "mrad", "px"].find((u) => u != null && (units as string[]).includes(u));
  return (want ?? "px") as KUnit;
}

/** Detector px -> `u` (px: 1). 0 when the dataset has no calibration for `u` (see {@link resolveK}). */
export function kFactor(c: Calib, u: KUnit): number {
  const f = u === "mrad" ? c?.mrad_per_px : u === "1/nm" ? c?.inv_nm_per_px : 1;
  return f != null && f > 0 ? f : 0;
}

export function kDigits(u: KUnit): number {
  return K_DIGITS[u] ?? K_DIGITS.px;
}

/** Factor, unit and readout decimals; falls back to px when `u` is not calibrated. */
export function resolveK(c: Calib, u: KUnit): { f: number; u: KUnit; d: number } {
  const f = kFactor(c, u);
  return f > 0 ? { f, u, d: kDigits(u) } : { f: 1, u: "px", d: K_DIGITS.px };
}

/** Value in unit `unit` (table / kv unit, "k" = detector px length) -> [factor, printed unit, decimals].
 *  Every unit other than "k" is printed as is; "k" columns choose their decimals for the k unit. */
export function conv(unit: string, digits: number, c: Calib, k: KUnit): [number, string, number] {
  if (unit !== "k") return [1, unit || "", digits];
  const K = resolveK(c, k);
  return [K.f, K.u, K.f === 1 ? digits : Math.max(0, digits - Math.floor(Math.log10(K.f)))];
}

/** Compact readout of an image value: 4 significant digits, exponent outside [1e-3, 1e5). */
export function fmt(v: number): string {
  if (v == null || v !== v) return "NaN";
  const a = Math.abs(v);
  return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(2) : +v.toPrecision(4) + "";
}

/** Signed fixed-point (k readout): "+0.44", "-1.32". */
export function kfmt(v: number, d: number): string {
  return (v >= 0 ? "+" : "") + v.toFixed(d);
}

/** Detector parameters in the chosen k unit, positions as k from the DP centre. Expects the ring /
 *  disk centre and ring r0 filled in (overlay/draw.ts `withDetectorDefaults`). */
export function detectorText(d: Detector, c: Calib, u: KUnit): string {
  const K = resolveK(c, u), [cy, cx] = c.centre, k = (v: number) => (v * K.f).toFixed(K.d);
  const at = (y: number, x: number) => `at k (${k(x - cx)}, ${k(y - cy)})`;
  if (d.kind === "ring") {
    const dy = d.cy ?? cy, dx = d.cx ?? cx;
    return `ring r ${k(d.r0 ?? 0)}–${k(d.r1)} ${K.u}` + (d.a1 != null || d.a0 != null ? `, ${d.a0 ?? 0} to ${d.a1 ?? 360}°` : "") + (dy !== cy || dx !== cx ? " " + at(dy, dx) : "");
  }
  if (d.kind === "disk") return `disk r ${k(d.r1)} ${K.u} ${at(d.cy ?? cy, d.cx ?? cx)}`;
  if (d.kind === "rect")
    return `rect kx ${k(d.x0 - cx - 0.5)}…${k(d.x1 - cx - 0.5)}, ky ${k(d.y0 - cy - 0.5)}…${k(d.y1 - cy - 0.5)} ${K.u}`;
  if (d.kind === "spots") return `${d.points.length} disks, r ${k(d.r)} ${K.u}`;
  if (d.kind === "combine") return d.parts.map((p) => `${p.weight < 0 ? "−" : "+"} ${detectorText(p.det, c, u)}`).join(" ");
  return (d as { kind: string }).kind;
}

/** The module object (contract check: `UnitsModule`). */
export const units: UnitsModule = { availableUnits, defaultUnit, kFactor, kDigits, conv, fmt };
