// One WebSocket per open dataset (protocol v1, docs/protocol-v1.md).
//
// * hello on open; status connecting -> live (hello answered) / retrying (reconnect after 2 s) / mismatch (close
//   4001 or a "protocol mismatch" error: no retry) / closed (close() called; never reported to handlers).
// * DP requests, latest wins: at most one request in flight; a newer query replaces the pending one. Every
//   answer is shown unless it is stale, i.e. older than a frame already delivered (a cache hit answers at once,
//   so a slower network answer to an older query must not overwrite it). While the pointer sweeps, the
//   answers to the queries that made it onto the wire are shown in order.
// * LRU cache (rect + poses + inpaint) answers repeats without the network (`cached: true`). A query equal to
//   the one in flight (or being decoded) joins it instead of asking again.
// * prefetch: low priority, only while no user query is pending or in flight; results only go into the cache.
// * Virtual images: requestVirtual -> rid; frames of older jobs are dropped; a lost connection fails the job.
//   requestPreview (while a detector is dragged) never cancels a preview in flight: it waits, replaced by newer
//   ones, so a continuous drag shows an image per round trip instead of none. requestVirtual overrides both.
// * Errors: an error for the in-flight DP unblocks the queue; errors of superseded requests are dropped.
// * Frames are decoded in the decode worker (lib/api.ts Decoder); the next DP request goes out while the
//   previous answer is decoded.
// * The socket records perf metrics "dp.server" (DpHeader.ms) and "dp.network" (round trip - server ms) for
//   every network answer; the app records "dp.client" (e.g. on-screen time - timing.received).

import type {
  DatasetSocket as DatasetSocketApi, DatasetSocketCtor, DpFrame, DpQuery, Histogram, SocketHandlers,
  SocketState, SocketStatus, VirtualFrame,
} from "./contracts";
import type { CalibValues, ComRequest, DatasetMeta, Detector, DpHeader, ErrorHeader, HelloHeader, VirtualHeader } from "./protocol";
import { CLOSE_PROTOCOL, DP_ACCEPT, PROTOCOL } from "./protocol";
import { decoder as sharedDecoder, wsUrl, type Decoder } from "./api";
import { peekHeader, type DecodedDp, type DecodedVirtual } from "./decode";
import { DEFAULT_CACHE_SIZE, DpCache, dpKey } from "./dpcache";
import { perf } from "./perf";

export const RETRY_MS = 2000;
export const MAX_DETECTORS = 8;

/** A final VirtualFrame also carries the histograms of its images (computed in the worker). */
export interface VirtualFrameExt extends VirtualFrame { hists?: Histogram[] }

export interface SocketOptions {
  cacheSize?: number;
  /** WebSocket URL (default: wsUrl(dataset.id), from the page location or setApiOrigin). */
  url?: string;
  /** WebSocket constructor (default: the global one); tests inject a fake. */
  WebSocket?: { new (url: string): WebSocket };
  decoder?: Decoder;
  retryMs?: number;
}

interface Req {
  q: DpQuery;
  key: string;
  rid: number;            // wire rid (0 until sent)
  seq: number;            // user request number; 0 = prefetch (cache only)
  requested: number;      // performance.now() of the requestDp call (or of the prefetch decision)
  sent: number;           // performance.now() when sent
}

interface VirtualJob { rid: number; msg: string; sent: boolean; preview: boolean }

const NOOP: SocketHandlers = { status() {}, dp() {}, virtual() {}, kept() {}, calib() {}, error() {} };

export class DatasetSocket implements DatasetSocketApi {
  private handlers: SocketHandlers;
  private readonly url: string;
  private readonly WS: { new (url: string): WebSocket };
  private readonly decoder: Decoder;
  private readonly retryMs: number;
  private readonly sig: [number, number];
  private readonly cache: DpCache;

  private ws: WebSocket | null = null;
  private open = false;
  private closed = false;
  private mismatch: string | null = null;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private current: SocketStatus = { state: "connecting" };
  private server: HelloHeader | undefined;

  private rid = 0;                        // wire request ids (DP and virtual)
  private seq = 0;                        // user DP requests
  private delivered = 0;                  // seq of the newest delivered DP frame
  private pending: Req | null = null;
  private inflight: Req | null = null;
  private decoding = new Map<string, Req>();
  private prefetchList: DpQuery[] = [];
  private virt: VirtualJob | null = null;
  private asked = new Set<number>();                // keep and calib requests whose errors are reported
  private nextPreview: VirtualJob | null = null;    // waits for the preview in flight
  private virtGen = 0;                    // bumped by every new / cancelled / failed virtual job

  constructor(dataset: DatasetMeta, handlers: SocketHandlers, opts: SocketOptions = {}) {
    this.handlers = handlers;
    this.url = opts.url ?? wsUrl(dataset.id);
    this.WS = opts.WebSocket ?? WebSocket;
    this.decoder = opts.decoder ?? sharedDecoder();
    this.retryMs = opts.retryMs ?? RETRY_MS;
    this.sig = [dataset.sig[0], dataset.sig[1]];
    this.cache = new DpCache(opts.cacheSize ?? DEFAULT_CACHE_SIZE);
    this.connect();
  }

  /** Current status (also after close(), when handlers are no longer called). */
  get status(): SocketStatus { return this.current; }
  get state(): SocketState { return this.current.state; }
  /** Number of cached DPs. */
  get cacheSize(): number { return this.cache.size; }

  // ---------------------------------------------------------------- DP

  requestDp(q: DpQuery): void {
    if (this.closed) return;
    const seq = ++this.seq, key = dpKey(q), now = performance.now();
    this.pending = null;                                  // superseded by this query
    const hit = this.cache.get(key);
    if (hit) {
      this.delivered = seq;
      this.handlers.dp({ ...hit, cached: true, timing: { requested: now, received: now, decoded: now } });
      this.flush();                                       // idle now: prefetch may go on
      return;
    }
    const same = this.inflight?.key === key ? this.inflight : this.decoding.get(key);
    if (same) {                                           // already on its way: wait for that answer
      same.seq = seq;
      same.requested = now;
      return;
    }
    this.pending = { q, key, rid: 0, seq, requested: now, sent: 0 };
    this.flush();
  }

  /** Drops the pending query and makes every answer still on its way stale (it only fills the cache): e.g. the
   *  pointer left the map and the view went back to the PACBED. */
  cancelDp(): void {
    this.pending = null;
    this.delivered = ++this.seq;
  }

  prefetch(qs: DpQuery[]): void {
    if (this.closed) return;
    const seen = new Set<string>();
    this.prefetchList = qs.filter((q) => {
      const k = dpKey(q);
      if (seen.has(k) || this.cache.has(k)) return false;
      seen.add(k);
      return true;
    });
    this.flush();
  }

  clearCache(): void {
    this.cache.clear();
  }

  private flush(): void {
    if (this.closed || !this.open || this.inflight) return;
    if (this.pending) {
      const p = this.pending;
      this.pending = null;
      this.send(p);
      return;
    }
    while (this.prefetchList.length) {
      const q = this.prefetchList.shift()!, key = dpKey(q);
      if (this.cache.has(key) || this.decoding.has(key)) continue;
      const now = performance.now();
      this.send({ q, key, rid: 0, seq: 0, requested: now, sent: now });
      return;
    }
  }

  private send(r: Req): void {
    r.rid = ++this.rid;
    r.sent = performance.now();
    const { y0, y1, x0, x1 } = r.q.rect;
    this.inflight = r;
    this.ws!.send(JSON.stringify({ op: "dp", rid: r.rid, y0, y1, x0, x1, poses: r.q.poses, inpaint: r.q.inpaint }));
  }

  private onDp(hdr: DpHeader, buf: ArrayBuffer, received: number): void {
    const req = this.inflight;
    if (!req || hdr.rid !== req.rid) return;              // not the request in flight: stale or foreign
    this.inflight = null;
    this.decoding.set(req.key, req);
    perf.record("dp.server", hdr.ms);
    perf.record("dp.network", received - req.sent - hdr.ms);
    this.flush();                                         // the next request goes out while this one decodes
    this.decoder.decode(buf, this.sig).then(
      (d) => this.onDecodedDp(req, d as DecodedDp, received),
      (e) => {
        if (this.decoding.get(req.key) === req) this.decoding.delete(req.key);
        if (this.closed) return;
        console.error("DP frame could not be decoded:", e);
        if (req.seq > this.delivered) this.handlers.error({ op: "error", rid: req.rid, message: `DP frame could not be decoded: ${e instanceof Error ? e.message : e}` });
      });
  }

  private onDecodedDp(req: Req, d: DecodedDp, received: number): void {
    if (this.decoding.get(req.key) === req) this.decoding.delete(req.key);
    if (this.closed) return;
    const frame: DpFrame = {
      hdr: d.hdr, image: d.image, hist: d.hist, cached: false,
      timing: { requested: req.requested, received, decoded: performance.now() },
    };
    this.cache.set(req.key, frame);
    if (req.seq > this.delivered) {
      this.delivered = req.seq;
      this.handlers.dp(frame);
    }
  }

  // ---------------------------------------------------------------- virtual images

  requestVirtual(what: Detector[] | ComRequest, inpaint: boolean): number {
    const job = this.virtualJob(what, inpaint, false);
    this.virtGen++;
    this.nextPreview = null;
    if (this.closed) return job.rid;
    this.virt = job;
    this.sendVirtual();
    return job.rid;
  }

  requestPreview(what: Detector[] | ComRequest, inpaint: boolean): number {
    const job = this.virtualJob(what, inpaint, true);
    if (this.closed) return job.rid;
    if (this.virt?.preview && this.virt.sent) {
      this.nextPreview = job;
      return job.rid;
    }
    this.virtGen++;                                       // replaces an exact image being computed
    this.virt = job;
    this.sendVirtual();
    return job.rid;
  }

  private virtualJob(what: Detector[] | ComRequest, inpaint: boolean, preview: boolean): VirtualJob {
    if (Array.isArray(what) && (what.length < 1 || what.length > MAX_DETECTORS)) {
      throw new RangeError(`a virtual image needs 1 to ${MAX_DETECTORS} detectors, got ${what.length}`);
    }
    const rid = ++this.rid, weights = Array.isArray(what) ? { dets: what } : { com: what };
    return { rid, preview, sent: false,
             msg: JSON.stringify({ op: "virtual", rid, ...weights, inpaint, keep: false, ...(preview ? { preview } : {}) }) };
  }

  cancelVirtual(): void {
    const job = this.virt;
    this.virt = this.nextPreview = null;
    this.virtGen++;
    if (job?.sent && this.open) this.ws!.send(JSON.stringify({ op: "cancel" }));
  }

  keep(image: number): number {
    return this.ask({ op: "keep", image });
  }

  setCalib(values: CalibValues): void {
    this.ask({ op: "calib", set: values });
  }

  private ask(msg: { op: string; [k: string]: unknown }): number {
    const rid = ++this.rid;
    if (this.open) {
      this.asked.add(rid);
      this.ws!.send(JSON.stringify({ ...msg, rid }));
    }
    return rid;
  }

  drop(layer: string): void {
    if (this.open) this.ws!.send(JSON.stringify({ op: "drop", rid: ++this.rid, layer }));
  }

  private sendVirtual(): void {
    if (!this.open || !this.virt || this.virt.sent) return;
    this.ws!.send(this.virt.msg);
    this.virt.sent = true;
  }

  private onVirtual(hdr: VirtualHeader, buf: ArrayBuffer): void {
    if (!this.virt || hdr.rid !== this.virt.rid) return;  // an older job
    if (hdr.final) {                                      // the job is over: on with the newest preview
      this.virt = this.nextPreview;
      this.nextPreview = null;
      this.sendVirtual();
    }
    const gen = this.virtGen;
    this.decoder.decode(buf, this.sig).then(
      (d) => {
        if (this.closed || gen !== this.virtGen) return;  // replaced or cancelled meanwhile
        const v = d as DecodedVirtual, f: VirtualFrameExt = { hdr: v.hdr, images: v.images };
        if (v.hists) f.hists = v.hists;
        this.handlers.virtual(f);
      },
      (e) => {
        if (this.closed || gen !== this.virtGen) return;
        console.error("virtual frame could not be decoded:", e);
        this.virt = this.nextPreview = null;
        this.virtGen++;
        this.handlers.error({ op: "error", rid: hdr.rid, message: `virtual frame could not be decoded: ${e instanceof Error ? e.message : e}` });
      });
  }

  // ---------------------------------------------------------------- connection

  private connect(): void {
    this.retryTimer = null;
    this.setStatus({ state: "connecting" });
    let ws: WebSocket;
    try {
      ws = new this.WS(this.url);
    } catch (e) {
      this.onClose(1006, e instanceof Error ? e.message : String(e));
      return;
    }
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    this.open = false;
    ws.onopen = () => {
      if (ws !== this.ws) return;
      this.open = true;
      ws.send(JSON.stringify({ op: "hello", protocol: PROTOCOL, accept: DP_ACCEPT }));   // answered by hello, or error + 4001
      this.sendVirtual();
      this.flush();
    };
    ws.onclose = (ev: CloseEvent) => { if (ws === this.ws) this.onClose(ev.code, ev.reason); };
    ws.onmessage = (ev: MessageEvent) => { if (ws === this.ws) this.onFrame(ev.data); };
    ws.onerror = () => {};                                // a close event follows
  }

  private onClose(code: number, reason: string): void {
    this.ws = null;
    this.open = false;
    this.asked.clear();
    const lost = this.inflight;                           // its answer will never come: ask again later
    this.inflight = null;
    if (lost && lost.seq === 0) this.prefetchList.unshift(lost.q);
    else if (lost && !this.pending && lost.seq > this.delivered) this.pending = lost;
    if (this.virt?.sent) {
      const rid = this.virt.rid;
      this.virt = this.nextPreview = null;
      this.virtGen++;
      this.handlers.error({ op: "error", rid, message: "connection lost: the virtual image was cancelled" });
      if (this.closed) return;
    }
    if (code === CLOSE_PROTOCOL || this.mismatch) {       // retrying cannot help: the page is stale
      this.setStatus({
        state: "mismatch", server: this.server,
        message: this.mismatch ?? `the server closed the connection (${code}${reason ? ": " + reason : ""})`,
      });
      return;
    }
    this.setStatus({ state: "retrying", server: this.server, message: `connection lost (${code}${reason ? ": " + reason : ""})` });
    this.retryTimer = setTimeout(() => this.connect(), this.retryMs);
  }

  private onFrame(data: unknown): void {
    if (typeof data === "string" || !(data as ArrayBuffer)?.byteLength) return;   // the server sends binary only
    const buf = data as ArrayBuffer, received = performance.now();
    let hdr;
    try {
      hdr = peekHeader(buf).hdr;
    } catch (e) {
      console.error("bad frame from the server:", e);
      return;
    }
    switch (hdr.op) {
      case "hello": return this.onHello(hdr);
      case "error": return this.onError(hdr);
      case "dp": return this.onDp(hdr, buf, received);
      case "virtual": return this.onVirtual(hdr, buf);
      case "kept": this.asked.delete(hdr.rid); return this.handlers.kept(hdr);
      case "calib": if (hdr.rid != null) this.asked.delete(hdr.rid); return this.handlers.calib(hdr);
    }
  }

  private onHello(hdr: HelloHeader): void {
    this.server = hdr;
    if (this.mismatch) return;
    if (hdr.protocol !== PROTOCOL) {
      this.mismatch = `protocol mismatch: the server (stemview ${hdr.version}) speaks protocol ${hdr.protocol}, ` +
        `this page speaks protocol ${PROTOCOL}`;
      this.setStatus({ state: "mismatch", message: this.mismatch, server: hdr });
      this.ws?.close();
      return;
    }
    this.setStatus({ state: "live", server: hdr });
  }

  private onError(hdr: ErrorHeader): void {
    if (/^protocol mismatch/.test(hdr.message)) {         // the server closes with 4001 next
      this.mismatch = hdr.message;
      this.setStatus({ state: "mismatch", message: hdr.message, server: this.server });
      return;
    }
    const rid = hdr.rid;
    let route: boolean;
    if (this.inflight && (rid === this.inflight.rid || rid == null)) {
      const req = this.inflight;                          // the DP in flight failed: unblock the queue
      this.inflight = null;
      route = rid == null || (req.seq > 0 && req.seq > this.delivered);   // prefetch failures stay silent
    } else if (this.virt && rid === this.virt.rid) {
      this.virt = this.nextPreview = null;
      this.virtGen++;
      route = true;
    } else if (rid != null && this.asked.delete(rid)) {
      route = true;
    } else {
      route = rid == null;                                // else: an error of a superseded request
    }
    if (route) this.handlers.error(hdr);
    this.flush();
  }

  private setStatus(s: SocketStatus): void {
    this.current = s;
    if (!this.closed) this.handlers.status(s);
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.handlers = NOOP;
    if (this.retryTimer !== null) clearTimeout(this.retryTimer);
    this.retryTimer = null;
    const ws = this.ws;
    this.ws = null;
    if (ws) {
      ws.onopen = ws.onclose = ws.onmessage = ws.onerror = null;
      try {
        if (this.open && this.virt?.sent) ws.send(JSON.stringify({ op: "cancel" }));   // spare the server
        ws.close(1000);
      } catch { /* already closing */ }
    }
    this.open = false;
    this.pending = this.inflight = this.virt = this.nextPreview = null;
    this.decoding.clear();
    this.prefetchList = [];
    this.current = { state: "closed", server: this.server };
  }
}

// the class satisfies the contract's constructor signature
const _ctor: DatasetSocketCtor = DatasetSocket;
void _ctor;
