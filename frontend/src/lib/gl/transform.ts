// View transform of an image view: screen = scale * image + offset, in CSS pixels relative to the view's
// top-left corner. Image pixel (i, j) covers [j, j + 1] x [i, i + 1] (x = column, y = row).
import type { PointerPos, ViewInfo } from "../contracts";

export interface Transform { scale: number; ox: number; oy: number }

/** A left-button press that moves further than this (CSS px) is a drag, not a click. */
export const DRAG_THRESHOLD = 3;
/** Zoom limits (CSS px per image pixel). */
export const MIN_SCALE = 1 / 1024;
export const MAX_SCALE = 4096;

export const IDENTITY: Transform = Object.freeze({ scale: 1, ox: 0, oy: 0 });

/** Whole image visible and centred. Views or images of zero size give the identity. */
export function fitTransform(viewW: number, viewH: number, imgW: number, imgH: number): Transform {
  if (!(viewW > 0 && viewH > 0 && imgW > 0 && imgH > 0)) return { ...IDENTITY };
  const scale = Math.min(viewW / imgW, viewH / imgH);
  return { scale, ox: (viewW - imgW * scale) / 2, oy: (viewH - imgH * scale) / 2 };
}

/** Zoom by `factor` keeping the image point under screen point (sx, sy) fixed; the scale is clamped to
 *  [MIN_SCALE, MAX_SCALE] (the factor is reduced accordingly, so the point still stays fixed). */
export function zoomAt(t: Transform, sx: number, sy: number, factor: number): Transform {
  const scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, t.scale * factor));
  const f = scale / t.scale;
  return { scale, ox: sx - (sx - t.ox) * f, oy: sy - (sy - t.oy) * f };
}

/** Zoom factor of a wheel event (exp(-deltaY * 0.0015) for pixel deltas); line and page deltas
 *  (Firefox) are converted to pixels first. */
export function wheelFactor(deltaY: number, deltaMode = 0, pageHeight = 800): number {
  const px = deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * pageHeight : deltaY;
  return Math.exp(-px * 0.0015);
}

export function panBy(t: Transform, dx: number, dy: number): Transform {
  return { scale: t.scale, ox: t.ox + dx, oy: t.oy + dy };
}

/** After the view changed size from (w0, h0) to (w1, h1), keep the image point at the view centre fixed. */
export function keepCentre(t: Transform, w0: number, h0: number, w1: number, h1: number): Transform {
  return { scale: t.scale, ox: t.ox + (w1 - w0) / 2, oy: t.oy + (h1 - h0) / 2 };
}

export function toImage(t: Transform, sx: number, sy: number): { x: number; y: number } {
  return { x: (sx - t.ox) / t.scale, y: (sy - t.oy) / t.scale };
}

export function toScreen(t: Transform, x: number, y: number): { x: number; y: number } {
  return { x: t.scale * x + t.ox, y: t.scale * y + t.oy };
}

/** Within the image [0, w) x [0, h). */
export function isInside(x: number, y: number, w: number, h: number): boolean {
  return x >= 0 && y >= 0 && x < w && y < h;
}

export function pointerPos(t: Transform, sx: number, sy: number, w: number, h: number): PointerPos {
  const p = toImage(t, sx, sy);
  return { x: p.x, y: p.y, inside: isInside(p.x, p.y, w, h) };
}

/** ViewInfo for overlay code: `px(n)` = n CSS pixels in image units; width / height = image size. */
export function viewInfo(t: Transform, imgW: number, imgH: number, viewW = Infinity, viewH = Infinity): ViewInfo {
  const scale = t.scale, a = toImage(t, 0, 0), b = toImage(t, viewW, viewH);
  return { scale, px: (n: number) => n / scale, width: imgW, height: imgH, visible: {
    x0: Math.max(0, viewW < Infinity ? a.x : 0), y0: Math.max(0, viewH < Infinity ? a.y : 0), x1: Math.min(imgW, b.x), y1: Math.min(imgH, b.y) } };
}

/** Canvas2D transform (a, b, c, d, e, f) that maps image units to device pixels of a canvas whose backing
 *  store has kx (ky) device pixels per CSS pixel horizontally (vertically). */
export function deviceMatrix(t: Transform, kx: number, ky: number): [number, number, number, number, number, number] {
  return [t.scale * kx, 0, 0, t.scale * ky, t.ox * kx, t.oy * ky];
}

