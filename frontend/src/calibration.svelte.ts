// Calibrating on screen: a circle put on the bright-field disk gives the centre and, with the convergence
// semi-angle, the size of a detector pixel. The values go to the server for the session; `calibToml` is what to put
// into the config to keep them.
import type { Calib, CalibValues, DiskFit } from "./lib/protocol";

export interface Circle { cy: number; cx: number; r: number }

export class CalibTool {
  circle = $state<Circle>({ cy: 0, cx: 0, r: 1 });
  semi = $state(0);                                  // convergence semi-angle, mrad; 0 = leave the pixel size alone
  ht = $state(0);                                    // kV; 0 = unknown
  step = $state(0);                                  // scan step; 0 = unknown
  private start: { semi: number; r: number };
  private drag: { dy: number; dx: number } | "edge" | null = null;

  /** Starts from the configured centre, else from the fitted disk. */
  constructor(c: Calib, fit: DiskFit | undefined, sig: [number, number]) {
    const known = c.source?.centre != null || !fit?.ok;
    const [cy, cx] = known ? c.centre : fit.centre;
    this.circle = { cy, cx, r: fit?.ok ? fit.radius : Math.min(...sig) / 8 };
    this.semi = c.mrad_per_px ? +(c.mrad_per_px * this.circle.r).toPrecision(4) : 0;
    this.start = { semi: this.semi, r: this.circle.r };
    this.ht = c.ht_kv ?? 0;
    this.step = c.scan_step;
  }

  /** Pointer in detector px (pixel centres at integers): near the edge or outside = resize, inside = move. */
  down(y: number, x: number, near: number): void {
    const { cy, cx, r } = this.circle, d = Math.hypot(y - cy, x - cx);
    this.drag = d > r - Math.min(near, r / 2) ? "edge" : { dy: cy - y, dx: cx - x };
  }

  move(y: number, x: number): void {
    const { cy, cx } = this.circle;
    if (this.drag === "edge") this.circle.r = Math.max(0.5, Math.hypot(y - cy, x - cx));
    else if (this.drag) Object.assign(this.circle, { cy: y + this.drag.dy, cx: x + this.drag.dx });
  }

  up(): void { this.drag = null; }

  mradPerPx = $derived(this.semi > 0 ? this.semi / this.circle.r : 0);

  /** What to set; the pixel size only if circle or semi-angle were changed (it may be known in 1/nm). */
  values(): CalibValues {
    const { cy, cx, r } = this.circle, sized = this.mradPerPx && (r !== this.start.r || this.semi !== this.start.semi), round = (v: number) => +v.toFixed(2);
    return { centre: [round(cy), round(cx)], ht_kv: this.ht > 0 ? this.ht : null, scan_step: this.step > 0 ? this.step : null,
             ...(sized ? { k_per_px: +this.mradPerPx.toPrecision(5), k_unit: "mrad" as const } : {}) };
  }
}

/** The [calib] table of a config with what is known of a calibration. */
export function calibToml(c: Calib): string {
  const out = ["[calib]"], src = c.source ?? {};
  if (src.centre !== null) out.push(`centre = [${c.centre.map((v) => +v.toFixed(3)).join(", ")}]`);
  if (c.k_per_px) out.push(`k_per_px = ${c.k_per_px}`, `k_unit = ${JSON.stringify(c.k_unit)}`);
  if (c.ht_kv) out.push(`ht_kv = ${c.ht_kv}`);
  if (c.scan_step) out.push(`scan_step = ${c.scan_step}`, `scan_unit = ${JSON.stringify(c.scan_unit)}`);
  if (c.rotation_deg != null) out.push(`rotation_deg = ${c.rotation_deg}`);
  if (c.flip != null) out.push(`flip = ${c.flip}`);
  return out.join("\n") + "\n";
}
