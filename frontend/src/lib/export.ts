// Image and data export. PNGs use the view's colormap and contrast with exactly the shader's mapping (one image
// pixel -> scale x scale output pixels), optionally with the view's overlay and a colorbar strip, and carry the
// view settings as JSON in an iTXt chunk ("stemview"). Raw data is written as float32 .npy (numpy.load reads it).
import type { Display, ImageData2D, OverlayFn, ViewInfo } from "./contracts";
import { NAN_RGB, lut, scaleRange, scaleValue, unscaleValue } from "./gl/colormaps";

/** Image pixel rectangle, end-exclusive. */
export interface Crop { x0: number; y0: number; x1: number; y1: number }

export interface PngOptions {
  scale?: number;                          // output pixels per image pixel (integer >= 1), default 1
  crop?: Crop | null;                      // part of the image to export, default all of it
  overlay?: OverlayFn | null;              // drawn in image coordinates, as on screen
  colorbar?: { unit?: string; format?: (v: number) => string } | null;
  meta?: Record<string, unknown>;          // stored as JSON in the PNG (iTXt "stemview")
}

const MAX_PIXELS = 64e6;                   // output size limit (canvas limits differ per browser)

export function cropImage(img: ImageData2D, c: Crop | null | undefined): ImageData2D {
  if (!c || (c.x0 === 0 && c.y0 === 0 && c.x1 === img.width && c.y1 === img.height)) return img;
  const w = c.x1 - c.x0, h = c.y1 - c.y0, out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) out.set(img.data.subarray((c.y0 + y) * img.width + c.x0, (c.y0 + y) * img.width + c.x1), y * w);
  return { data: out, width: w, height: h };
}

/** RGBA pixels of `img` under display `d`: the LUT index rule of the shader (colormaps.lutIndex), NaN grey. */
export function colorize(img: ImageData2D, d: Display): Uint8ClampedArray<ArrayBuffer> {
  const n = img.width * img.height, out = new Uint8ClampedArray(new ArrayBuffer(4 * n)), L = lut(d.cmap);
  const { a, inv } = scaleRange(d.vmin, d.vmax, d.scale), s = d.scale, data = img.data;
  for (let i = 0; i < n; i++) {
    const v = data[i], o = 4 * i;
    out[o + 3] = 255;
    if (v !== v) { out[o] = NAN_RGB[0]; out[o + 1] = NAN_RGB[1]; out[o + 2] = NAN_RGB[2]; continue; }
    const u = s === "linear" ? v : scaleValue(v, s);
    let q = Math.trunc((u - a) * inv);
    q = q > 0 ? (q > 255 ? 255 : q) : 0;
    out[o] = L[3 * q]; out[o + 1] = L[3 * q + 1]; out[o + 2] = L[3 * q + 2];
  }
  return out;
}

function fmtDefault(v: number): string {
  if (v == null || v !== v) return "NaN";
  const a = Math.abs(v);
  return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(2) : +v.toPrecision(4) + "";
}

/** PNG of `img` as displayed with `d`. */
export async function renderPng(img: ImageData2D, d: Display, o: PngOptions = {}): Promise<Blob> {
  const s = Math.max(1, Math.round(o.scale ?? 1)), c = o.crop ?? { x0: 0, y0: 0, x1: img.width, y1: img.height };
  const part = cropImage(img, c), W = part.width * s, H = part.height * s;
  const fs = Math.min(28, Math.max(11, Math.round(W / 55)));             // colorbar font size
  const barH = o.colorbar ? Math.round(fs * 3.2) : 0;
  if (W * (H + barH) > MAX_PIXELS) throw new Error(`the image would be ${W} x ${H + barH} px: choose a smaller scale`);

  const src = document.createElement("canvas");                            // the image at one pixel per pixel
  src.width = part.width; src.height = part.height;
  src.getContext("2d")!.putImageData(new ImageData(colorize(part, d), part.width, part.height), 0, 0);

  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H + barH;
  const ctx = cv.getContext("2d")!;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(src, 0, 0, W, H);
  if (o.overlay) {
    const k = Math.max(1, Math.round(Math.min(W, H) / 500));             // line widths grow with the output
    const vi: ViewInfo = { scale: s, px: (n: number) => (n * k) / s, width: img.width, height: img.height, visible: c };
    ctx.save();
    ctx.beginPath(); ctx.rect(0, 0, W, H); ctx.clip();
    ctx.setTransform(s, 0, 0, s, -c.x0 * s, -c.y0 * s);
    try { o.overlay(ctx, vi); } finally { ctx.restore(); }
  }
  if (o.colorbar) drawColorbar(ctx, d, { x: 0, y: H, w: W, h: barH, fs, unit: o.colorbar.unit ?? "", format: o.colorbar.format ?? fmtDefault });

  const blob = await new Promise<Blob | null>((res) => cv.toBlob(res, "image/png"));
  if (!blob) throw new Error("the browser could not encode the PNG");
  if (!o.meta) return blob;
  const png = withText(new Uint8Array(await blob.arrayBuffer()), "stemview", JSON.stringify(o.meta));
  return new Blob([png as BlobPart], { type: "image/png" });
}

function drawColorbar(ctx: CanvasRenderingContext2D, d: Display,
                      b: { x: number; y: number; w: number; h: number; fs: number; unit: string; format: (v: number) => string }) {
  const pad = Math.round(b.fs * 0.6), barY = b.y + pad, barH = Math.round(b.fs * 0.8), L = lut(d.cmap);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(b.x, b.y, b.w, b.h);
  const x0 = b.x + pad, bw = Math.max(1, b.w - 2 * pad);
  for (let i = 0; i < bw; i++) {                                          // linear in the scaled value, as the image
    const q = Math.min(255, Math.floor((i / bw) * 256));
    ctx.fillStyle = `rgb(${L[3 * q]},${L[3 * q + 1]},${L[3 * q + 2]})`;
    ctx.fillRect(x0 + i, barY, 1, barH);
  }
  ctx.strokeStyle = "#888"; ctx.lineWidth = 1;
  ctx.strokeRect(x0 - 0.5, barY - 0.5, bw + 1, barH + 1);
  const u = b.unit ? ` ${b.unit}` : "", ty = barY + barH + Math.round(b.fs * 0.3);
  ctx.fillStyle = "#111111"; ctx.font = `${b.fs}px system-ui, -apple-system, "Segoe UI", sans-serif`; ctx.textBaseline = "top";
  ctx.textAlign = "left"; ctx.fillText(b.format(d.vmin) + u, x0, ty);
  ctx.textAlign = "right"; ctx.fillText(b.format(d.vmax) + u, x0 + bw, ty);
  if (d.scale !== "linear") {
    const mid = unscaleValue((scaleValue(d.vmin, d.scale) + scaleValue(d.vmax, d.scale)) / 2, d.scale);
    ctx.textAlign = "center"; ctx.fillText(`${d.scale} scale · middle ${b.format(mid)}${u}`, x0 + bw / 2, ty);
  }
}

// ------------------------------------------------------------------ PNG metadata (iTXt)

let CRC: Uint32Array | null = null;
export function crc32(bytes: Uint8Array): number {
  if (!CRC) {
    CRC = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      CRC[n] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** `png` with an uncompressed iTXt chunk (UTF-8 text) right after IHDR. */
export function withText(png: Uint8Array, keyword: string, text: string): Uint8Array {
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  if (png.length < 33 || sig.some((b, i) => png[i] !== b)) throw new Error("not a PNG");
  const enc = new TextEncoder(), key = enc.encode(keyword), txt = enc.encode(text);
  const data = new Uint8Array(key.length + 5 + txt.length);           // keyword \0 flag method lang\0 tkey\0 text
  data.set(key, 0); data.set(txt, key.length + 5);
  const chunk = new Uint8Array(12 + data.length), dv = new DataView(chunk.buffer);
  dv.setUint32(0, data.length);
  chunk.set(enc.encode("iTXt"), 4); chunk.set(data, 8);
  dv.setUint32(8 + data.length, crc32(chunk.subarray(4, 8 + data.length)));
  const ihdrEnd = 8 + 12 + new DataView(png.buffer, png.byteOffset).getUint32(8);
  const out = new Uint8Array(png.length + chunk.length);
  out.set(png.subarray(0, ihdrEnd), 0); out.set(chunk, ihdrEnd); out.set(png.subarray(ihdrEnd), ihdrEnd + chunk.length);
  return out;
}

/** The text of the first iTXt chunk with `keyword`, or null. */
export function readText(png: Uint8Array, keyword: string): string | null {
  const dv = new DataView(png.buffer, png.byteOffset, png.byteLength), dec = new TextDecoder();
  for (let p = 8; p + 12 <= png.length;) {
    const len = dv.getUint32(p), type = dec.decode(png.subarray(p + 4, p + 8)), body = png.subarray(p + 8, p + 8 + len);
    if (type === "iTXt") {
      const z = body.indexOf(0);
      if (dec.decode(body.subarray(0, z)) === keyword) {
        let q = z + 3;                                                    // flag, method
        q = body.indexOf(0, q) + 1; q = body.indexOf(0, q) + 1;          // language tag, translated keyword
        return dec.decode(body.subarray(q));
      }
    }
    if (type === "IEND") break;
    p += 12 + len;
  }
  return null;
}

// ------------------------------------------------------------------ .npy

/** float32 .npy (format 1.0, C order) of the image (cropped), shape (height, width). */
export function npy(img: ImageData2D, crop?: Crop | null): Blob {
  const part = cropImage(img, crop);
  let header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${part.height}, ${part.width}), }`;
  header += " ".repeat((64 - ((10 + header.length + 1) % 64)) % 64) + "\n";   // magic + data start 64-aligned
  const head = new Uint8Array(10 + header.length);
  head.set([0x93, 78, 85, 77, 80, 89, 1, 0], 0);                             // \x93NUMPY v1.0
  new DataView(head.buffer).setUint16(8, header.length, true);
  head.set(new TextEncoder().encode(header), 10);
  const le = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
  let data = new Float32Array(part.data);                                    // copy: never hand out a shared buffer
  if (!le) {                                                                  // big-endian host: store little-endian
    const dv = new DataView(data.buffer), out = new Float32Array(data.length), odv = new DataView(out.buffer);
    for (let i = 0; i < data.length; i++) odv.setFloat32(4 * i, dv.getFloat32(4 * i), true);
    data = out;
  }
  return new Blob([head, data as BlobPart], { type: "application/octet-stream" });
}

// ------------------------------------------------------------------ saving

/** File-name-safe text: letters, digits, . _ - ; other runs become one "_". */
export function safeName(s: string): string {
  return s.normalize("NFKD").replace(/[^\w.-]+/g, "_").replace(/_+/g, "_").replace(/^[_.]+|_+$/g, "").slice(0, 120)
    || "stemview";
}

/** Saves `blob` as a download named `name` (the desktop app asks where to save it). */
export function download(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob), a = document.createElement("a");
  a.href = url; a.download = name; a.rel = "noopener"; a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);                        // the download may start late
}
