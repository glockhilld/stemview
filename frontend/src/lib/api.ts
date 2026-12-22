// REST client (protocol v1) and the shared decode worker client.
//
// Images arrive as float32 little-endian (every platform the client runs on is little-endian). Histograms of
// layers and of the PACBED are computed in the decode worker (lib/decode.worker.ts); without Worker support
// (tests, Node) everything runs inline.

import type { ApiModule, DetectorInfo, Histogram, LayerImage } from "./contracts";
import type { DatasetMeta, Prim, ServerInfo } from "./protocol";
import { API } from "./protocol";
import { decodeFrame, type Decoded } from "./decode";
import { histogram } from "./histogram";

// ------------------------------------------------------------------ base URLs

let origin = "";                    // "" = same origin as the page (relative URLs)

/** Talk to a server other than the page's origin (Node scripts, tests): e.g. "http://127.0.0.1:9123". */
export function setApiOrigin(o: string): void {
  origin = o.replace(/\/+$/, "");
}

/** Absolute or page-relative URL of an API path ("/datasets/" -> "/api/v1/datasets/"). */
export function apiUrl(path: string): string {
  return `${origin}${API}${path}`;
}

const dsPath = (ds: string) => `/datasets/${encodeURIComponent(ds)}`;

/** WebSocket URL of a dataset: ws(s):// + the page's host (or the configured origin) + API. */
export function wsUrl(ds: string): string {
  const base = origin || `${location.protocol}//${location.host}`;
  return base.replace(/^http/, "ws") + `${API}${dsPath(ds)}/ws`;
}

// ------------------------------------------------------------------ errors

/** A non-2xx answer: `status` and the response body (message: "GET <url>: <status> <body start>"). */
export class HttpError extends Error {
  constructor(readonly status: number, readonly body: string, readonly url: string) {
    super(`GET ${url}: ${status}${body ? " " + body.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim().slice(0, 200) : ""}`);
    this.name = "HttpError";
  }
}

async function get(path: string, signal?: AbortSignal): Promise<Response> {
  const url = apiUrl(path);
  const r = await fetch(url, { signal });
  if (!r.ok) {
    let body = "";
    try { body = await r.text(); } catch { /* aborted or unreadable */ }
    throw new HttpError(r.status, body, url);
  }
  return r;
}

async function json<T>(path: string, signal?: AbortSignal): Promise<T> {
  return (await (await get(path, signal)).json()) as T;
}

function floats(buf: ArrayBuffer, what: string): Float32Array {
  if (buf.byteLength % 4) throw new Error(`${what}: ${buf.byteLength} bytes is not a float32 array`);
  return new Float32Array(buf);
}

function header<T>(r: Response, name: string): T {
  const v = r.headers.get(name);
  if (v == null) throw new Error(`missing ${name} header (is the response exposed to the client?)`);
  return JSON.parse(v) as T;
}

// ------------------------------------------------------------------ REST

export function fetchInfo(): Promise<ServerInfo> {
  return json<ServerInfo>("/info");
}

export function fetchDatasets(): Promise<DatasetMeta[]> {
  return json<DatasetMeta[]>("/datasets/");
}

export async function fetchLayer(ds: string, layer: string, signal?: AbortSignal): Promise<LayerImage> {
  const r = await get(`${dsPath(ds)}/layers/${encodeURIComponent(layer)}`, signal);
  const [height, width] = header<[number, number]>(r, "X-Shape");
  const range = header<[number, number]>(r, "X-Range");
  const raw = floats(await r.arrayBuffer(), `layer ${layer}`);
  if (raw.length !== width * height) throw new Error(`layer ${layer}: ${raw.length} values, X-Shape ${height}x${width}`);
  const { data, hist } = await decoder().histogram(raw);
  signal?.throwIfAborted();
  return { data, width, height, range, hist };
}

export async function fetchDetector(ds: string, sig: [number, number], signal?: AbortSignal): Promise<DetectorInfo> {
  const r = await get(`${dsPath(ds)}/detector`, signal);
  const buf = await r.arrayBuffer(), n = sig[0] * sig[1];
  if (buf.byteLength !== 5 * n) throw new Error(`detector: ${buf.byteLength} bytes, expected ${5 * n} for ${sig[0]}x${sig[1]}`);
  const mask = new Uint8Array(buf.slice(4 * n));
  const { data, hist } = await decoder().histogram(new Float32Array(buf, 0, n));
  signal?.throwIfAborted();
  return { pacbed: data, mask, hist, frames: header(r, "X-Frames"), fit: header(r, "X-Fit"), detectors: header(r, "X-Detectors") };
}

export function fetchOverlay(ds: string, signal?: AbortSignal): Promise<Prim[]> {
  return json<Prim[]>(`${dsPath(ds)}/overlay`, signal);
}

export const apiModule: ApiModule = { fetchInfo, fetchDatasets, fetchLayer, fetchDetector, fetchOverlay };

// ------------------------------------------------------------------ decode worker client

type Job =
  | { op: "frame"; buf: ArrayBuffer; sig?: [number, number] }
  | { op: "hist"; data: Float32Array };
interface Pending { job: Job; resolve(v: unknown): void; reject(e: Error): void }

/** Runs decodeFrame / histogram in the decode worker (results in request order), inline until the worker has
 *  started, and for good when no Worker can be started or it fails. Inputs are transferred: do not use `buf` /
 *  `data` after passing them. */
export class Decoder {
  private worker: Worker | null = null;
  private ready = false;                         // the worker posted "ready": its module loaded
  private pending = new Map<number, Pending>();
  private nextId = 1;

  constructor(useWorker: boolean = typeof Worker !== "undefined") {
    if (!useWorker) return;
    try {
      this.worker = new Worker(new URL("./decode.worker.ts", import.meta.url), { type: "module" });
      this.worker.onmessage = (e: MessageEvent<{ id: number; ok?: unknown; err?: string; ready?: true }>) => {
        if (e.data.ready) { this.ready = true; return; }
        const p = this.pending.get(e.data.id);
        if (!p) return;
        this.pending.delete(e.data.id);
        if (e.data.err !== undefined) p.reject(new Error(e.data.err));
        else p.resolve(e.data.ok);
      };
      this.worker.onerror = (e) => this.fallback(e.message || "decode worker failed");
    } catch (e) {
      this.worker = null;
      console.warn("decode worker unavailable, decoding inline:", e);
    }
  }

  /** True when jobs run in a Worker. */
  get threaded(): boolean { return this.worker !== null && this.ready; }

  decode(buf: ArrayBuffer, sig?: [number, number]): Promise<Decoded> {
    return this.run({ op: "frame", buf, sig }) as Promise<Decoded>;
  }

  /** Histogram of `data`; resolves with the (transferred back) array and its histogram. */
  histogram(data: Float32Array): Promise<{ data: Float32Array; hist: Histogram }> {
    if (data.byteOffset !== 0 || data.byteLength !== data.buffer.byteLength) data = data.slice();   // owns its buffer
    return this.run({ op: "hist", data }) as Promise<{ data: Float32Array; hist: Histogram }>;
  }

  private run(job: Job): Promise<unknown> {
    if (!this.worker || !this.ready) return Promise.resolve().then(() => inline(job));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { job, resolve, reject });
      const transfer = job.op === "frame" ? [job.buf] : [job.data.buffer as ArrayBuffer];
      this.worker!.postMessage({ id, ...job }, transfer);
    });
  }

  /** The worker died: decode inline from now on. Jobs it still held are lost with it (their inputs were
   *  transferred), so they fail. */
  private fallback(msg: string): void {
    console.warn("decode worker failed, decoding inline:", msg);
    this.worker?.terminate();
    this.worker = null;
    for (const p of this.pending.values()) p.reject(new Error(`decode worker failed: ${msg}`));
    this.pending.clear();
  }

  terminate(): void {
    this.fallback("terminated");
  }
}

function inline(job: Job): unknown {
  return job.op === "frame" ? decodeFrame(job.buf, job.sig) : { data: job.data, hist: histogram(job.data) };
}

let shared: Decoder | null = null;
/** The decoder shared by the REST functions and every DatasetSocket (one worker for the page). */
export function decoder(): Decoder {
  return (shared ??= new Decoder());
}
