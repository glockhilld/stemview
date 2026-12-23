// Server frames (docs/protocol-v1.md, server.pack): u32 LE header length (padding included) | JSON header |
// spaces up to a multiple of 4 | payload. Pure functions: used inside the decode worker and, where no Worker
// exists (tests, Node scripts), inline on the main thread.

import type { Histogram } from "./contracts";
import type { DpHeader, ErrorHeader, HelloHeader, ServerHeader, VirtualHeader } from "./protocol";
import { histogram, histogramSparse } from "./histogram";

export interface DecodedDp { hdr: DpHeader; image: Float32Array; hist: Histogram }
/** `images[j]` are views on the frame buffer; `hists` only on final frames (they become layers). */
export interface DecodedVirtual { hdr: VirtualHeader; images: Float32Array[]; hists?: Histogram[] }
export interface DecodedHello { hdr: HelloHeader }
export interface DecodedError { hdr: ErrorHeader }
export type Decoded = DecodedDp | DecodedVirtual | DecodedHello | DecodedError;

const utf8 = new TextDecoder();

/** Header and payload offset of a frame, without touching the payload. */
export function peekHeader(buf: ArrayBuffer): { hdr: ServerHeader; offset: number } {
  if (buf.byteLength < 4) throw new Error(`frame of ${buf.byteLength} bytes has no header`);
  const n = new DataView(buf).getUint32(0, true);
  if (4 + n > buf.byteLength) throw new Error(`frame header of ${n} bytes exceeds the frame (${buf.byteLength})`);
  const hdr = JSON.parse(utf8.decode(new Uint8Array(buf, 4, n))) as ServerHeader;
  if (!hdr || typeof hdr !== "object" || typeof hdr.op !== "string") throw new Error("frame header has no op");
  return { hdr, offset: 4 + n };
}

export interface DecodeOptions {
  /** Histograms of the images of final virtual frames (default true). */
  virtualHists?: boolean;
}

/** Decodes one server frame. `sig` = (sy, sx) is required for sparse DP frames (and checked for dense ones). */
export function decodeFrame(buf: ArrayBuffer, sig?: [number, number], opts: DecodeOptions = {}): Decoded {
  const { hdr, offset } = peekHeader(buf);
  const payload = buf.byteLength - offset;
  switch (hdr.op) {
    case "dp": return decodeDp(buf, hdr, offset, payload, sig);
    case "virtual": {
      const [ny, nx] = hdr.shape, k = hdr.k, step = hdr.step ?? 1;
      const h = Math.ceil(ny / step), w = Math.ceil(nx / step), n = h * w;
      if (payload !== 4 * n * k) throw new Error(`virtual frame: payload of ${payload} bytes, expected ${4 * n * k}`);
      const images: Float32Array[] = [];
      for (let j = 0; j < k; j++) {
        const im = new Float32Array(buf, offset + 4 * n * j, n);
        images.push(step > 1 ? enlarge(im, w, step, ny, nx) : im);
      }
      const out: DecodedVirtual = { hdr, images };
      if (hdr.final && !hdr.preview && opts.virtualHists !== false) out.hists = images.map((im) => histogram(im));
      return out;
    }
    case "hello": case "kept": case "dropped": case "calib": return { hdr } as Decoded;
    case "error": return { hdr };
    default: throw new Error(`unknown frame op ${JSON.stringify((hdr as { op: unknown }).op)}`);
  }
}

/** A coarse image (every step-th pixel, w wide) repeated to the full ny x nx grid, so pixels stay scan positions. */
function enlarge(im: Float32Array, w: number, step: number, ny: number, nx: number): Float32Array {
  const out = new Float32Array(ny * nx);
  for (let y = 0; y < ny; y++) {
    const from = Math.floor(y / step) * w, to = y * nx;
    if (y % step) out.copyWithin(to, to - nx, to);
    else for (let x = 0; x < nx; x++) out[to + x] = im[from + ((x / step) | 0)];
  }
  return out;
}

function decodeDp(buf: ArrayBuffer, hdr: DpHeader, offset: number, payload: number,
                  sig?: [number, number]): DecodedDp {
  const dtype = hdr.dtype ?? "f4";
  if (dtype !== "f4" && dtype !== "u2") throw new Error(`DP frame with unknown dtype ${JSON.stringify(dtype)}`);
  const size = dtype === "u2" ? 2 : 4;
  if (hdr.enc === "dense") {
    const n = payload / size;
    if (!Number.isInteger(n)) throw new Error(`dense DP: payload of ${payload} bytes`);
    if (sig && n !== sig[0] * sig[1]) throw new Error(`dense DP of ${n} pixels, detector ${sig[0]}x${sig[1]}`);
    const image = dtype === "u2" ? Float32Array.from(new Uint16Array(buf, offset, n))
      : new Float32Array(buf.slice(offset, offset + payload));                  // owns its buffer
    return { hdr, image, hist: histogram(image) };
  }
  if (hdr.enc === "sparse") {
    if (!sig) throw new Error("sparse DP: the detector size (sig) is needed");
    const nnz = hdr.nnz ?? 0, npix = sig[0] * sig[1];
    if (payload !== (4 + size) * nnz) throw new Error(`sparse DP: payload of ${payload} bytes, expected ${(4 + size) * nnz}`);
    const idx = new Uint32Array(buf, offset, nnz);
    const val = dtype === "u2" ? Float32Array.from(new Uint16Array(buf, offset + 4 * nnz, nnz))
      : new Float32Array(buf, offset + 4 * nnz, nnz);
    const image = new Float32Array(npix);
    let inside = 0;
    for (let i = 0; i < nnz; i++) {
      const j = idx[i];
      if (j < npix) { image[j] = val[i]; inside++; }
    }
    if (inside !== nnz) throw new Error(`sparse DP: ${nnz - inside} indices outside the ${sig[0]}x${sig[1]} detector`);
    return { hdr, image, hist: histogramSparse(val, npix - nnz) };
  }
  throw new Error(`DP frame with unknown encoding ${JSON.stringify(hdr.enc)}`);
}

/** The server's pack() (tests, mock servers): `header` is an object or ready JSON text; non-ASCII characters are
 *  escaped as Python's json.dumps does, and the header is padded with spaces to a multiple of 4. */
export function encodeFrame(header: object | string, payload?: ArrayBufferView | ArrayBuffer): ArrayBuffer {
  const text = (typeof header === "string" ? header : JSON.stringify(header))
    .replace(/[\u0080-\uffff]/g, (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
  const pad = (4 - ((4 + text.length) % 4)) % 4, n = text.length + pad;
  const body = payload === undefined ? new Uint8Array(0)
    : payload instanceof ArrayBuffer ? new Uint8Array(payload)
    : new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength);
  const out = new Uint8Array(4 + n + body.byteLength);
  new DataView(out.buffer).setUint32(0, n, true);
  for (let i = 0; i < text.length; i++) out[4 + i] = text.charCodeAt(i);
  out.fill(0x20, 4 + text.length, 4 + n);
  out.set(body, 4 + n);
  return out.buffer;
}

/** The distinct ArrayBuffers behind a decoded frame (for postMessage transfer lists). */
export function transferables(d: Decoded | { data: Float32Array; hist: Histogram }): ArrayBuffer[] {
  const set = new Set<ArrayBuffer>();
  const add = (a: { buffer: ArrayBufferLike }) => { if (a.buffer instanceof ArrayBuffer) set.add(a.buffer); };
  if ("data" in d) { add(d.data); add(d.hist.counts); }
  else if ("image" in d) { add(d.image); add(d.hist.counts); }
  else if ("images" in d) { d.images.forEach(add); d.hists?.forEach((h) => add(h.counts)); }
  return [...set];
}
