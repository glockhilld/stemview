// Canvas2D overlay drawing. Every function draws in image coordinates: the context is
// already transformed so that image pixel (i, j) covers [j, j+1] x [i, i+1]; v.px(n) is n CSS px in image units.
// Primitives use detector px with integer values at pixel centres, hence the + 0.5 on the canvas. Colours are
// theme-independent (overlays sit on dark images).

import type { DrawModule, ViewInfo } from "../contracts";
import { type Line, niceLength } from "../profile";
import type { Detector, Key, Prim, Rect } from "../protocol";

type Ctx = CanvasRenderingContext2D;

/** Primitive style -> colour (plugins name styles, the client owns the colours). */
export const OVERLAY_STYLE: Record<string, string> = {
  fg: "#ffffff", primary: "#4cd18a", secondary: "#ff9f43", muted: "#9aa0ad", accent: "#ffd23f", warn: "#ff6b6b",
};

/** The other overlay colours. */
export const OVERLAY_COLORS = {
  hilite: "#ffffff",                     // hovered key
  centre: "#4fe3ff",                     // DP centre cross
  axes: "rgba(255,255,255,.55)",         // k axes lines
  axesText: "rgba(255,255,255,.85)",
  detector: "#00e5ff",                   // virtual detector outline
  detectorFill: "rgba(0,229,255,.12)",
  detectorMinus: "#ff6b6b",              // a part that is subtracted
  detectorMinusFill: "rgba(255,107,107,.14)",
  line: "#ffd23f",                       // line of a profile
  picked: [255, 210, 63, 110],           // positions within the chosen range of values
  selHover: "#4fe3ff",                   // real-space selection, following the pointer
  selLocked: "#ffd23f",                  // real-space selection, locked
  selHalo: "rgba(0,0,0,.75)",
  roiDrag: "#4fa3ff",                    // ROI rectangle while dragging
} as const;

/** Mask code -> RGBA (0 none, 1 inpainted, 2 beam stop). */
export const MASK_RGBA: Record<number, [number, number, number, number]> = {
  1: [255, 60, 60, 150],
  2: [60, 140, 255, 70],
};

const ok = (x: number | null | undefined): x is number => x != null && Number.isFinite(x);

/** Keys are int or string on the wire; compare them as strings. */
export function sameKey(a: Key | null | undefined, b: Key | null | undefined): boolean {
  return a != null && b != null && String(a) === String(b);
}

/** Primitives in visible groups with finite coordinates (circles need r, vectors dy and dx). */
export function visiblePrims(prims: Prim[], visible: (group: string) => boolean): Prim[] {
  return prims.filter((p) =>
    visible(p.group) && ok(p.cy) && ok(p.cx) &&
    (p.kind !== "circle" || ok(p.r)) && (p.kind !== "vector" || (ok(p.dy) && ok(p.dx))));
}

// ------------------------------------------------------------------ shapes
function circle(c: Ctx, x: number, y: number, r: number) { c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI); c.stroke(); }
function plus(c: Ctx, x: number, y: number, s: number) {
  c.beginPath(); c.moveTo(x - s, y); c.lineTo(x + s, y); c.moveTo(x, y - s); c.lineTo(x, y + s); c.stroke();
}
function cross(c: Ctx, x: number, y: number, s: number, diag = false) {
  if (!diag) return plus(c, x, y, s);
  c.beginPath(); c.moveTo(x - s, y - s); c.lineTo(x + s, y + s); c.moveTo(x - s, y + s); c.lineTo(x + s, y - s); c.stroke();
}
function arrow(c: Ctx, x0: number, y0: number, x1: number, y1: number, h: number) {
  const a = Math.atan2(y1 - y0, x1 - x0), L = Math.hypot(x1 - x0, y1 - y0);
  if (L < 1e-3) return;
  c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1);
  const hh = Math.min(h, L * 0.5);
  c.lineTo(x1 - hh * Math.cos(a - 0.45), y1 - hh * Math.sin(a - 0.45));
  c.moveTo(x1, y1); c.lineTo(x1 - hh * Math.cos(a + 0.45), y1 - hh * Math.sin(a + 0.45));
  c.stroke();
}

// ------------------------------------------------------------------ primitives
function drawPrim(c: Ctx, v: ViewInfo, p: Prim, lw: number, hl: boolean, vectorScale: number) {
  const col = hl ? OVERLAY_COLORS.hilite : OVERLAY_STYLE[p.style] || OVERLAY_STYLE.fg;
  const x = (p.cx as number) + 0.5, y = (p.cy as number) + 0.5;
  c.strokeStyle = col; c.fillStyle = col; c.lineWidth = hl ? 2 * lw : lw;
  if (p.kind === "circle") {
    c.setLineDash(p.dash ? [v.px(3), v.px(3)] : []);
    circle(c, x, y, p.r as number);
    c.setLineDash([]);
  } else if (p.kind === "marker") {
    if (p.shape === "dot") { c.beginPath(); c.arc(x, y, v.px(hl ? 3.5 : 2.5), 0, 2 * Math.PI); c.fill(); }
    else cross(c, x, y, v.px(p.shape === "cross" ? 4 : 5), p.shape === "cross");
  } else if (p.kind === "vector") {
    const s = +vectorScale || 0;
    if (s > 0) arrow(c, x, y, x + s * (p.dx as number), y + s * (p.dy as number), v.px(5));
  } else if (p.kind === "label") {
    c.font = `${hl ? "bold " : ""}${v.px(11)}px sans-serif`;
    c.textAlign = "start"; c.textBaseline = "alphabetic";
    c.fillText(String(p.text), x, y);
  }
}

/** Plugin primitives in visible groups; the hovered key in white at double width, drawn on top. */
export function drawPrims(c: Ctx, v: ViewInfo, prims: Prim[],
                          o: { visible: (group: string) => boolean; vectorScale: number; hoverKey: Key | null }): void {
  const lw = v.px(1.4);
  const ps = visiblePrims(prims, o.visible), hl = (p: Prim) => sameKey(p.key, o.hoverKey);
  for (const p of ps) if (!hl(p)) drawPrim(c, v, p, lw, false, o.vectorScale);
  for (const p of ps) if (hl(p)) drawPrim(c, v, p, lw, true, o.vectorScale);
}

/** DP centre cross; `centre` = (cy, cx) detector px. */
export function drawCentre(c: Ctx, v: ViewInfo, centre: [number, number]): void {
  const [cy, cx] = centre;
  c.strokeStyle = OVERLAY_COLORS.centre; c.lineWidth = v.px(1.4);
  plus(c, cx + 0.5, cy + 0.5, v.px(6));
}

// ------------------------------------------------------------------ k axes
/** Tick step of the k axes: the smallest 1 / 2 / 5 x 10^n (in the k unit) that is >= `raw` = 45 CSS px in that
 *  unit. Returns the step in detector px, in the k unit, and the label decimals. */
export function kAxisTicks(px45: number, factor: number): { step: number; kstep: number; dec: number } {
  const raw = px45 * factor, e = Math.pow(10, Math.floor(Math.log10(raw)));
  const kstep = [1, 2, 5, 10].map((m) => m * e).find((m) => m >= raw) as number;
  const step = kstep / factor;
  const dec = Math.max(0, -Math.floor(Math.log10(step * factor) + 1e-9));
  return { step, kstep, dec };
}

/** k axes through the DP centre (kx -> right, ky -> down); ticks >= ~45 CSS px apart at the current zoom. */
export function drawKAxes(c: Ctx, v: ViewInfo,
                          o: { centre: [number, number]; sig: [number, number]; factor: number; unit: string }): void {
  const [cy, cx] = o.centre, [sy, sx] = o.sig, ox = cx + 0.5, oy = cy + 0.5;
  const good = o.factor > 0 && Number.isFinite(o.factor), f = good ? o.factor : 1, unit = good ? o.unit : "px";
  const { step, dec } = kAxisTicks(v.px(45), f);
  const t = v.px(4);
  c.lineWidth = v.px(1); c.strokeStyle = OVERLAY_COLORS.axes;
  c.beginPath(); c.moveTo(0, oy); c.lineTo(sx, oy); c.moveTo(ox, 0); c.lineTo(ox, sy); c.stroke();
  c.font = `${v.px(10)}px ui-monospace, Menlo, monospace`; c.fillStyle = OVERLAY_COLORS.axesText;
  c.beginPath();
  for (let i = Math.ceil(-ox / step); i * step <= sx - ox; i++) {
    if (!i) continue;
    const x = ox + i * step; c.moveTo(x, oy - t); c.lineTo(x, oy + t);
    c.textAlign = "center"; c.textBaseline = "top"; c.fillText((i * step * f).toFixed(dec), x, oy + t * 1.4);
  }
  for (let i = Math.ceil(-oy / step); i * step <= sy - oy; i++) {
    if (!i) continue;
    const y = oy + i * step; c.moveTo(ox - t, y); c.lineTo(ox + t, y);
    c.textAlign = "left"; c.textBaseline = "middle"; c.fillText((i * step * f).toFixed(dec), ox + t * 1.6, y);
  }
  c.stroke();
  c.textAlign = "right"; c.textBaseline = "bottom"; c.fillText(`kx [${unit}]`, sx - v.px(4), oy - t * 1.4);
  c.textAlign = "left"; c.textBaseline = "bottom"; c.fillText(`ky [${unit}]`, ox + t * 1.6, sy - v.px(4));
  c.textAlign = "start"; c.textBaseline = "alphabetic";
}

// ------------------------------------------------------------------ virtual detector
/** Ring / disk centre defaults to the DP centre, ring r0 to 0 (as on the server). Returns a copy. */
export function withDetectorDefaults(det: Detector, centre: [number, number]): Detector {
  const d = structuredClone(det), [cy, cx] = centre;
  if (d.kind === "combine") d.parts = d.parts.map((p) => ({ ...p, det: withDetectorDefaults(p.det, centre) as typeof p.det }));
  if (d.kind === "ring" || d.kind === "disk") { d.cy ??= cy; d.cx ??= cx; }
  if (d.kind === "ring") d.r0 ??= 0;
  return d;
}

/** Virtual detector outline + translucent even-odd fill (rings and overlapping spots stay hollow). `o.centre`
 *  fills in missing ring / disk centres (default (0, 0)). */
export function drawDetector(c: Ctx, v: ViewInfo, det: Detector | null, o?: { centre?: [number, number]; minus?: boolean }): void {
  if (!det) return;
  if (det.kind === "combine") { for (const p of det.parts) drawDetector(c, v, p.det, { ...o, minus: p.weight < 0 }); return; }
  const [ccy, ccx] = o?.centre ?? [0, 0], minus = o?.minus;
  c.strokeStyle = minus ? OVERLAY_COLORS.detectorMinus : OVERLAY_COLORS.detector; c.lineWidth = v.px(1.5);
  c.fillStyle = minus ? OVERLAY_COLORS.detectorMinusFill : OVERLAY_COLORS.detectorFill;
  c.beginPath();
  if (det.kind === "ring") {
    const cx = (det.cx ?? ccx) + 0.5, cy = (det.cy ?? ccy) + 0.5, r0 = det.r0 ?? 0;
    const a = ((det.a0 ?? 0) * Math.PI) / 180, b = ((det.a1 ?? 360) * Math.PI) / 180;
    if (b - a >= 2 * Math.PI) { c.arc(cx, cy, det.r1, 0, 2 * Math.PI); c.moveTo(cx + r0, cy); c.arc(cx, cy, r0, 0, 2 * Math.PI, true); }
    else { c.arc(cx, cy, det.r1, a, b); c.arc(cx, cy, r0, b, a, true); c.closePath(); }
  } else if (det.kind === "disk") c.arc((det.cx ?? ccx) + 0.5, (det.cy ?? ccy) + 0.5, det.r1, 0, 2 * Math.PI);
  else if (det.kind === "rect") c.rect(det.x0, det.y0, det.x1 - det.x0, det.y1 - det.y0);
  else if (det.kind === "spots")
    for (const [y, x] of det.points) { c.moveTo(x + 0.5 + det.r, y + 0.5); c.arc(x + 0.5, y + 0.5, det.r, 0, 2 * Math.PI); }
  c.fill("evenodd"); c.stroke();
}

// ------------------------------------------------------------------ mask
const maskCache = new WeakMap<Uint8Array, HTMLCanvasElement | null>();

/** RGBA image of the mask codes (sx * sy * 4). */
export function maskRGBA(mask: Uint8Array, n: number, colors: Record<number, readonly number[]> = MASK_RGBA): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(4 * n);
  for (let i = 0; i < n; i++) {
    const col = colors[mask[i]];
    if (col) { out[4 * i] = col[0]; out[4 * i + 1] = col[1]; out[4 * i + 2] = col[2]; out[4 * i + 3] = col[3]; }
  }
  return out;
}

/** Mask codes as a translucent image (inpainted red, beam stop blue); the bitmap is built once per mask array. */
export function drawMask(c: Ctx, _v: ViewInfo, mask: Uint8Array, sig: [number, number], colors?: Record<number, readonly number[]>): void {
  const [sy, sx] = sig;
  let cv = maskCache.get(mask);
  if (cv === undefined) {
    cv = document.createElement("canvas"); cv.width = sx; cv.height = sy;
    const mc = cv.getContext("2d");
    if (mc) { const id = mc.createImageData(sx, sy); id.data.set(maskRGBA(mask, sx * sy, colors)); mc.putImageData(id, 0, 0); }
    else cv = null;
    maskCache.set(mask, cv);
  }
  if (cv) c.drawImage(cv, 0, 0);
}

// ------------------------------------------------------------------ real-space selection
/** Locked / hover selection on the map: a pixel cross (with the pixel square when zoomed in) or the ROI rectangle
 *  (when `roi` or the selection covers more than one pixel), over a dark halo visible on any colormap. */
export function drawSelection(c: Ctx, v: ViewInfo, sel: Rect | null, o: { locked: boolean; roi: boolean }): void {
  if (!sel) return;
  const lw = v.px(1.5);
  const { y0, y1, x0, x1 } = sel;
  const cx = x0 + 0.5, cy = y0 + 0.5, g = v.px(6), L = v.px(20);
  const rect = o.roi || (y1 - y0) * (x1 - x0) > 1;
  const path = () => {
    c.beginPath();
    if (rect) { c.rect(x0, y0, x1 - x0, y1 - y0); return; }
    c.moveTo(cx - L, cy); c.lineTo(cx - g, cy); c.moveTo(cx + g, cy); c.lineTo(cx + L, cy);
    c.moveTo(cx, cy - L); c.lineTo(cx, cy - g); c.moveTo(cx, cy + g); c.lineTo(cx, cy + L);
    if (v.scale > 4) c.rect(x0, y0, 1, 1);
  };
  path(); c.strokeStyle = OVERLAY_COLORS.selHalo; c.lineWidth = lw * 2.6; c.stroke();
  path(); c.strokeStyle = o.locked ? OVERLAY_COLORS.selLocked : OVERLAY_COLORS.selHover; c.lineWidth = lw; c.stroke();
}

/** Dashed rectangle of an ROI being dragged (grid coordinates, end-exclusive). */
export function drawRoiDrag(c: Ctx, v: ViewInfo, r: Rect): void {
  c.strokeStyle = OVERLAY_COLORS.roiDrag; c.lineWidth = v.px(1.5); c.setLineDash([v.px(4), v.px(3)]);
  c.strokeRect(r.x0, r.y0, r.x1 - r.x0, r.y1 - r.y0);
  c.setLineDash([]);
}

// ------------------------------------------------------------------ measuring
/** The line of a profile, with its ends and the width it averages over. */
export function drawLine(c: Ctx, v: ViewInfo, l: Line, width = 1): void {
  const L = Math.hypot(l.y1 - l.y0, l.x1 - l.x0) || 1, ny = (l.x1 - l.x0) / L, nx = -(l.y1 - l.y0) / L, w = width / 2, t = Math.max(w, v.px(5));
  const path = () => {
    c.beginPath(); c.moveTo(l.x0, l.y0); c.lineTo(l.x1, l.y1);
    for (const [x, y] of [[l.x0, l.y0], [l.x1, l.y1]]) { c.moveTo(x - t * nx, y - t * ny); c.lineTo(x + t * nx, y + t * ny); }
  };
  path(); c.strokeStyle = OVERLAY_COLORS.selHalo; c.lineWidth = v.px(3.5); c.stroke();
  path(); c.strokeStyle = OVERLAY_COLORS.line; c.lineWidth = v.px(1.4); c.stroke();
  if (width <= 1) return;
  c.setLineDash([v.px(3), v.px(3)]); c.lineWidth = v.px(1); c.beginPath();
  for (const s of [-w, w]) { c.moveTo(l.x0 + s * nx, l.y0 + s * ny); c.lineTo(l.x1 + s * nx, l.y1 + s * ny); }
  c.stroke(); c.setLineDash([]);
}

/** Scale bar in the lower left corner of what is visible: about a fifth of the width, a 1 / 2 / 5 x 10^n length. `per`:
 *  units per image pixel; 0 = unknown, no bar. */
export function drawScaleBar(c: Ctx, v: ViewInfo, per: number, unit: string): void {
  const { x0, x1, y1 } = v.visible;
  if (!(per > 0) || !(x1 > x0)) return;
  const len = niceLength(((x1 - x0) * per) / 6), w = len / per, x = x0 + v.px(10), y = y1 - v.px(10), h = v.px(4);
  c.font = `600 ${v.px(12)}px system-ui, sans-serif`; c.textAlign = "center"; c.textBaseline = "bottom"; c.lineJoin = "round";
  const text = `${+len.toPrecision(3)} ${unit}`;
  c.strokeStyle = "rgba(0,0,0,.7)"; c.lineWidth = v.px(2.5);
  c.strokeRect(x, y - h, w, h); c.strokeText(text, x + w / 2, y - h - v.px(2));
  c.fillStyle = "#fff"; c.fillRect(x, y - h, w, h); c.fillText(text, x + w / 2, y - h - v.px(2));
  c.textAlign = "start"; c.textBaseline = "alphabetic"; c.lineJoin = "miter";
}

// ------------------------------------------------------------------ hit testing
/** Key of the nearest keyed primitive under the pointer `p` (image coordinates): within r + 3 px of a circle or
 *  6 CSS px of a marker; only visible groups and keyed primitives; the nearest wins. Returns the primitive's key. */
export function keyAt(prims: Prim[], p: { x: number; y: number }, v: ViewInfo,
                      visible: (group: string) => boolean): Key | null {
  const y = p.y - 0.5, x = p.x - 0.5;                              // pointer in primitive coordinates
  let best: Key | null = null, bd = Infinity;
  for (const q of visiblePrims(prims, visible)) {
    if (q.key == null) continue;
    const lim = q.kind === "circle" ? (q.r as number) + 3 : q.kind === "marker" ? v.px(6) : -1;
    const d = Math.hypot((q.cy as number) - y, (q.cx as number) - x);
    if (d <= lim && d < bd) { bd = d; best = q.key; }
  }
  return best;
}

// ------------------------------------------------------------------ the whole DP overlay
/** The DP overlay in its drawing order: mask, centre, primitives, k axes, detector. */
export function drawDPOverlay(c: Ctx, v: ViewInfo, o: {
  sig: [number, number]; centre: [number, number]; prims: Prim[];
  visible: (group: string) => boolean; vectorScale: number; hoverKey: Key | null;
  mask?: Uint8Array | null; axes?: { factor: number; unit: string } | null; det?: Detector | null;
  circle?: { cy: number; cx: number; r: number } | null;
  line?: { line: Line; width: number } | null; bar?: { per: number; unit: string } | null;
}): void {
  if (o.mask) drawMask(c, v, o.mask, o.sig);
  drawCentre(c, v, o.centre);
  drawPrims(c, v, o.prims, o);
  if (o.axes) drawKAxes(c, v, { centre: o.centre, sig: o.sig, factor: o.axes.factor, unit: o.axes.unit });
  drawDetector(c, v, o.det ?? null, { centre: o.centre });
  if (o.circle) drawPrims(c, v, [
    { kind: "circle", ...o.circle, dash: false, group: "", style: "primary" },
    { kind: "marker", ...o.circle, shape: "plus", group: "", style: "primary" }], { visible: () => true, vectorScale: 0, hoverKey: null });
  if (o.line) drawLine(c, v, o.line.line, o.line.width);
  if (o.bar) drawScaleBar(c, v, o.bar.per, o.bar.unit);
}

/** The module object (contract check: `DrawModule`). */
export const draw: DrawModule = {
  OVERLAY_STYLE, drawPrims, drawCentre, drawKAxes, drawDetector, drawMask, drawSelection, keyAt,
};
