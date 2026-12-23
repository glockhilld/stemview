// Colormaps and display scales (256-entry RGB lookup tables built by
// linear interpolation between a few control points; the perceptual maps are close approximations).
import type { Scale } from "../contracts";

const STOPS: Record<string, readonly (readonly [number, number, number])[]> = {
  gray: [[0, 0, 0], [255, 255, 255]],
  viridis: [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137],
            [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]],
  inferno: [[0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85], [227, 89, 51],
            [249, 140, 10], [249, 201, 50], [252, 255, 164]],
  magma: [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100],
          [251, 135, 97], [254, 194, 135], [252, 253, 191]],
  RdBu_r: [[5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [209, 229, 240], [247, 247, 247],
           [253, 219, 199], [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31]],
  PiYG: [[142, 1, 82], [197, 27, 125], [222, 119, 174], [241, 182, 218], [253, 224, 239], [247, 247, 247],
         [230, 245, 208], [184, 225, 134], [127, 188, 65], [77, 146, 33], [39, 100, 25]],
  hue: [[31, 185, 200], [78, 176, 228], [128, 163, 239], [170, 149, 231], [202, 138, 205], [222, 132, 168],
        [229, 134, 127], [221, 144, 89], [198, 158, 67], [162, 173, 81], [115, 184, 118], [61, 188, 160],
        [31, 185, 200]],     // cyclic, equal lightness: for angles
};

/** The server's colormap names, in its order. */
export const CMAPS: readonly string[] = Object.freeze(Object.keys(STOPS));

/** Colour of NaN pixels (rgb(40, 40, 48)). */
export const NAN_RGB: readonly [number, number, number] = [40, 40, 48];

const rgbCache = new Map<string, Uint8Array>();
const rgbaCache = new Map<string, Uint8Array>();

/** 256 * 3 RGB lookup table; unknown names fall back to gray. Cached: do not modify the returned array. */
export function lut(name: string): Uint8Array {
  const hit = rgbCache.get(name);
  if (hit) return hit;
  const s = STOPS[name] ?? STOPS.gray;
  // Uint8ClampedArray rounds half to even
  const out = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (s.length - 1);
    const a = Math.min(Math.floor(t), s.length - 2), f = t - a;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = s[a][c] * (1 - f) + s[a + 1][c] * f;
  }
  const u8 = new Uint8Array(out.buffer);
  rgbCache.set(name, u8);
  return u8;
}

/** 256 * 4 RGBA (alpha 255) version of `lut`, the layout of the 256x1 colormap texture. Cached. */
export function lutRGBA(name: string): Uint8Array {
  const hit = rgbaCache.get(name);
  if (hit) return hit;
  const L = lut(name), out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    out[4 * i] = L[3 * i]; out[4 * i + 1] = L[3 * i + 1]; out[4 * i + 2] = L[3 * i + 2]; out[4 * i + 3] = 255;
  }
  rgbaCache.set(name, out);
  return out;
}

/** Display scale applied to values and to vmin / vmax: log = log1p(max(v, 0)),
 *  sqrt = sqrt(max(v, 0)). NaN stays NaN. */
export function scaleValue(v: number, scale: Scale): number {
  if (scale === "log") return Math.log1p(Math.max(v, 0));
  if (scale === "sqrt") return Math.sqrt(Math.max(v, 0));
  return v;
}

/** Inverse of `scaleValue` on its range (log: expm1, sqrt: square). */
export function unscaleValue(u: number, scale: Scale): number {
  if (scale === "log") return Math.expm1(u);
  if (scale === "sqrt") return u * u;
  return u;
}

/** Lookup-table index of value v (the rule the shader reproduces): with a = scaled vmin,
 *  b = scaled vmax, index = clamp(trunc((scaled v - a) * 255 / (b - a)), 0, 255); b == a uses 255. -1 for NaN. */
export function lutIndex(v: number, vmin: number, vmax: number, scale: Scale): number {
  if (v !== v) return -1;
  const { a, inv } = scaleRange(vmin, vmax, scale);
  const q = Math.trunc((scaleValue(v, scale) - a) * inv);
  return q > 0 ? (q > 255 ? 255 : q) : 0;               // also maps -0 and NaN to 0
}

/** Scaled lower limit and index factor 255 / (b - a) used by `lutIndex` and the shader. Non-finite limits
 *  are treated as 0 / 1 so that the view never turns into a single NaN colour. */
export function scaleRange(vmin: number, vmax: number, scale: Scale): { a: number; inv: number } {
  let a = scaleValue(vmin, scale), b = scaleValue(vmax, scale);
  if (!Number.isFinite(a)) a = 0;
  if (!Number.isFinite(b)) b = a + 1;
  return { a, inv: 255 / (b - a || 1) };
}
