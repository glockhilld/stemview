import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DatasetSocket, RETRY_MS, type SocketOptions, type VirtualFrameExt } from "./socket";
import { Decoder } from "./api";
import { encodeFrame } from "./decode";
import { perf } from "./perf";
import type { DpFrame, DpQuery, SocketHandlers, SocketStatus } from "./contracts";
import type { CalibHeader, DatasetMeta, Detector, ErrorHeader, KeptHeader } from "./protocol";

// ------------------------------------------------------------------ fakes

class FakeWS {
  static all: FakeWS[] = [];
  static last(): FakeWS { return FakeWS.all[FakeWS.all.length - 1]; }
  binaryType = "blob";
  readyState = 0;
  onopen: ((e: unknown) => void) | null = null;
  onclose: ((e: unknown) => void) | null = null;
  onmessage: ((e: unknown) => void) | null = null;
  onerror: ((e: unknown) => void) | null = null;
  sent: any[] = [];
  closedWith: number | undefined | null = null;       // null: close() not called
  constructor(readonly url: string) { FakeWS.all.push(this); }
  send(s: string) {
    if (this.readyState !== 1) throw new Error("InvalidStateError: not open");
    this.sent.push(JSON.parse(s));
  }
  close(code?: number) { this.closedWith = code; this.readyState = 2; }
  // ---- server side
  accept() { this.readyState = 1; this.onopen?.({}); }
  hello(protocol = 1) { this.frame({ op: "hello", protocol, version: "0.2.0" }); }
  frame(hdr: object, payload?: ArrayBufferView) { this.onmessage?.({ data: encodeFrame(hdr, payload) }); }
  error(rid: number | null, message = "ValueError: boom") { this.frame({ op: "error", rid, message }); }
  drop(code = 1006, reason = "") { this.readyState = 3; this.onclose?.({ code, reason }); }
  dps() { return this.sent.filter((m) => m.op === "dp"); }
  lastDp() { const d = this.dps(); return d[d.length - 1]; }
  /** Dense answer to a DP request: every pixel = `v`. */
  answer(req: any, v = 1, ms = 2) {
    const { rid, y0, y1, x0, x1 } = req;
    this.frame({ op: "dp", rid, y0, y1, x0, x1, n: 1, total: 16 * v, max: v, ms, enc: "dense", result: null },
               new Float32Array(16).fill(v));
  }
  /** Preview of a scan of `shape`, every `step`-th row and column. */
  preview(rid: number, shape = [2, 2], step = 1, values = [1, 1, 1, 1]) {
    this.frame({ op: "virtual", rid, k: 1, done: shape[0], total: shape[0], final: true, preview: true, step, shape,
                 ranges: [[0, 1]], names: ["v"], seconds: 0.01 }, new Float32Array(values));
  }
  /** Virtual frame of k images of 2x2. */
  virtual(rid: number, final = false, k = 1, v = 1) {
    this.frame({ op: "virtual", rid, k, done: final ? 2 : 1, total: 2, final, shape: [2, 2],
                 ranges: Array.from({ length: k }, () => [0, v]), ...(final ? { layers: ["virtual_1_0"], names: ["v"], seconds: 0.1 } : {}) },
               new Float32Array(4 * k).fill(v));
  }
}

const META: DatasetMeta = {
  id: "ds 1", name: "test", shape: [10, 10], grid: [0, 10, 0, 10], sig: [4, 4], n_poses: 2, inpaint: true,
  calib: { centre: [2, 2], k_per_px: 1, k_unit: "mrad", ht_kv: null, mrad_per_px: 1, inv_nm_per_px: 0, scan_step: 1, scan_unit: "nm" },
  layers: [], overlay_groups: [], detectors: [], plugins: [], preview: true,
};
const RING: Detector = { kind: "ring", r0: 1, r1: 3 };
const DISK: Detector = { kind: "disk", r1: 2 };

const q = (y: number, x: number, extra: Partial<DpQuery> = {}): DpQuery =>
  ({ rect: { y0: y, y1: y + 1, x0: x, x1: x + 1 }, poses: null, inpaint: true, ...extra });

function recorder() {
  const log = { status: [] as SocketStatus[], dp: [] as DpFrame[], virtual: [] as VirtualFrameExt[], kept: [] as KeptHeader[], calib: [] as CalibHeader[], error: [] as ErrorHeader[] };
  const h: SocketHandlers = {
    status: (s) => log.status.push(s), dp: (f) => log.dp.push(f),
    virtual: (f) => log.virtual.push(f), kept: (h) => log.kept.push(h), calib: (h) => log.calib.push(h), error: (e) => log.error.push(e),
  };
  return { log, h };
}

const WS = FakeWS as unknown as { new (url: string): WebSocket };

function make(opts: SocketOptions = {}) {
  const { log, h } = recorder();
  const s = new DatasetSocket(META, h, { WebSocket: WS, decoder: new Decoder(false), url: "ws://test/ws", ...opts });
  return { s, log, ws: FakeWS.last() };
}

/** A socket whose connection is open and answered hello. */
function live(opts: SocketOptions = {}) {
  const r = make(opts);
  r.ws.accept();
  r.ws.hello();
  return r;
}

async function settle() { for (let i = 0; i < 20; i++) await Promise.resolve(); }
const xs = (log: { dp: DpFrame[] }) => log.dp.map((f) => f.hdr.x0);
const states = (log: { status: SocketStatus[] }) => log.status.map((x) => x.state);

beforeEach(() => { FakeWS.all = []; vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

// ------------------------------------------------------------------ connection

describe("connection", () => {
  it("connects to ws://<page host>/api/v1/datasets/<id>/ws in arraybuffer mode", () => {
    const { h } = recorder();
    new DatasetSocket(META, h, { WebSocket: WS, decoder: new Decoder(false) });
    expect(FakeWS.last().url).toBe(`ws://${location.host}/api/v1/datasets/ds%201/ws`);
    expect(FakeWS.last().binaryType).toBe("arraybuffer");
  });

  it("sends hello on open and goes live when the server answers", () => {
    const { s, log, ws } = make();
    expect(states(log)).toEqual(["connecting"]);
    ws.accept();
    expect(ws.sent).toEqual([{ op: "hello", protocol: 1, accept: ["u2"] }]);
    expect(states(log)).toEqual(["connecting"]);
    ws.hello();
    expect(log.status.at(-1)).toEqual({ state: "live", server: { op: "hello", protocol: 1, version: "0.2.0" } });
    expect(s.state).toBe("live");
  });

  it("reconnects 2 s after losing the connection and asks again for the DP in flight", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(1, 1));
    expect(ws.dps()).toHaveLength(1);
    ws.drop(1006);
    expect(log.status.at(-1)).toMatchObject({ state: "retrying", message: expect.stringContaining("1006") });
    vi.advanceTimersByTime(RETRY_MS - 1);
    expect(FakeWS.all).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(FakeWS.all).toHaveLength(2);
    expect(log.status.at(-1)!.state).toBe("connecting");
    const ws2 = FakeWS.last();
    ws2.accept();
    expect(ws2.sent[0]).toEqual({ op: "hello", protocol: 1, accept: ["u2"] });
    const again = ws2.lastDp();
    expect(again).toMatchObject({ x0: 1, y0: 1 });
    expect(again.rid).not.toBe(ws.dps()[0].rid);
    ws2.hello();
    expect(states(log)).toEqual(["connecting", "live", "retrying", "connecting", "live"]);
    // a late frame on the dead socket is ignored
    ws.answer(ws.dps()[0], 5);
    await settle();
    expect(log.dp).toHaveLength(0);
    ws2.answer(again, 6);
    await settle();
    expect(log.dp.map((f) => f.image[0])).toEqual([6]);
  });

  it("keeps retrying while the server is down", () => {
    const { log, ws } = make();
    ws.drop(1006);
    vi.advanceTimersByTime(RETRY_MS);
    FakeWS.last().drop(1006);
    vi.advanceTimersByTime(RETRY_MS);
    expect(FakeWS.all).toHaveLength(3);
    expect(states(log)).toEqual(["connecting", "retrying", "connecting", "retrying", "connecting"]);
  });

  it("close code 4001: protocol mismatch, no retry", () => {
    const { log, ws } = live();
    ws.drop(4001, "protocol mismatch");
    expect(log.status.at(-1)).toMatchObject({ state: "mismatch", message: expect.stringContaining("4001: protocol mismatch") });
    vi.advanceTimersByTime(10 * RETRY_MS);
    expect(FakeWS.all).toHaveLength(1);
  });

  it("a protocol-mismatch error: mismatch with the server's message, no retry whatever the close code", () => {
    const { log, ws } = make();
    ws.accept();
    const msg = "protocol mismatch: the client speaks protocol 1, this server (stemview 9.0) speaks protocol 2";
    ws.error(null, msg);
    expect(log.status.at(-1)).toMatchObject({ state: "mismatch", message: msg });
    ws.drop(1000);
    expect(log.status.at(-1)).toMatchObject({ state: "mismatch", message: msg });
    vi.advanceTimersByTime(10 * RETRY_MS);
    expect(FakeWS.all).toHaveLength(1);
    expect(log.error).toEqual([]);                          // reported through the status only
  });

  it("a hello with another protocol number: mismatch, the client closes", () => {
    const { log, ws } = make();
    ws.accept();
    ws.hello(2);
    expect(log.status.at(-1)).toMatchObject({ state: "mismatch", message: expect.stringMatching(/protocol 2/) });
    expect(ws.closedWith).not.toBeNull();
    ws.drop(1000);
    vi.advanceTimersByTime(10 * RETRY_MS);
    expect(FakeWS.all).toHaveLength(1);
  });

  it("a WebSocket constructor that throws counts as a lost connection", () => {
    let n = 0;
    class Bad { constructor() { n++; throw new SyntaxError("bad url"); } }
    const { log, h } = recorder();
    new DatasetSocket(META, h, { WebSocket: Bad as unknown as typeof WS, decoder: new Decoder(false), url: "x" });
    expect(log.status.at(-1)).toMatchObject({ state: "retrying", message: expect.stringContaining("bad url") });
    vi.advanceTimersByTime(RETRY_MS);
    expect(n).toBe(2);
  });
});

// ------------------------------------------------------------------ DP requests

describe("DP requests", () => {
  it("queries before the connection opens go out once it is open", async () => {
    const { s, log, ws } = make();
    s.requestDp(q(0, 1));
    s.requestDp(q(0, 2));
    ws.accept();
    expect(ws.dps()).toEqual([{ op: "dp", rid: 1, y0: 0, y1: 1, x0: 2, x1: 3, poses: null, inpaint: true }]);
    ws.answer(ws.lastDp());
    await settle();
    expect(xs(log)).toEqual([2]);
  });

  it("latest wins: one request in flight, a newer query replaces the pending one", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    s.requestDp(q(0, 1));
    s.requestDp(q(0, 2));
    expect(ws.dps().map((m) => m.x0)).toEqual([0]);
    ws.answer(ws.dps()[0]);
    expect(ws.dps().map((m) => m.x0)).toEqual([0, 2]);     // sent on arrival, before decoding
    await settle();
    ws.answer(ws.dps()[1]);
    await settle();
    expect(xs(log)).toEqual([0, 2]);                       // (0, 1) was never asked for
    expect(log.dp.every((f) => !f.cached)).toBe(true);
  });

  it("sends rect, poses and inpaint as given", () => {
    const { s, ws } = live();
    s.requestDp({ rect: { y0: 2, y1: 5, x0: 3, x1: 7 }, poses: [1], inpaint: false });
    expect(ws.lastDp()).toEqual({ op: "dp", rid: 1, y0: 2, y1: 5, x0: 3, x1: 7, poses: [1], inpaint: false });
  });

  it("drops answers that are not for the request in flight", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    const a = ws.lastDp();
    ws.answer({ ...a, rid: a.rid + 40 });                  // foreign rid
    s.requestDp(q(0, 1));
    expect(ws.dps()).toHaveLength(1);                      // still blocked by the request in flight
    await settle();
    expect(log.dp).toHaveLength(0);
    ws.answer(a);
    ws.answer(a);                                          // duplicate
    await settle();
    expect(xs(log)).toEqual([0]);
    expect(ws.dps()).toHaveLength(2);
  });

  it("never delivers an answer older than a frame already shown (cache hit overtakes the network)", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 5));
    ws.answer(ws.lastDp(), 5);
    await settle();
    s.requestDp(q(0, 6));                                  // in flight
    s.requestDp(q(0, 5));                                  // cache hit: shown at once
    expect(log.dp.map((f) => [f.hdr.x0, f.cached])).toEqual([[5, false], [5, true]]);
    ws.answer(ws.lastDp(), 6);                             // the older query's answer
    await settle();
    expect(log.dp).toHaveLength(2);                        // not shown ...
    s.requestDp(q(0, 6));                                  // ... but cached
    expect(log.dp.at(-1)).toMatchObject({ cached: true, hdr: { x0: 6 } });
    expect(ws.dps()).toHaveLength(2);
  });

  it("stale answers are dropped even when they finish decoding after a newer cache hit", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 1));
    ws.answer(ws.lastDp(), 1);
    await settle();
    s.requestDp(q(0, 2));
    ws.answer(ws.lastDp(), 2);                             // arrived, decoding ...
    s.requestDp(q(0, 1));                                  // ... meanwhile a cache hit
    await settle();
    expect(xs(log)).toEqual([1, 1]);
  });

  it("the LRU cache answers repeats without the network and evicts the least recently used", async () => {
    const { s, log, ws } = live({ cacheSize: 2 });
    for (const x of [0, 1]) { s.requestDp(q(0, x)); ws.answer(ws.lastDp(), x); await settle(); }
    s.requestDp(q(0, 0));                                  // hit: (0, 0) becomes the most recent
    expect(log.dp.at(-1)).toMatchObject({ cached: true, hdr: { x0: 0 } });
    s.requestDp(q(0, 2)); ws.answer(ws.lastDp(), 2); await settle();     // evicts (0, 1)
    expect(s.cacheSize).toBe(2);
    const sent = ws.dps().length;
    s.requestDp(q(0, 0));
    expect(log.dp.at(-1)!.cached).toBe(true);
    s.requestDp(q(0, 1));
    expect(ws.dps()).toHaveLength(sent + 1);               // evicted: asked again
  });

  it("the cache key is rect + poses + inpaint", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0)); ws.answer(ws.lastDp()); await settle();
    s.requestDp(q(0, 0, { poses: [1] })); ws.answer(ws.lastDp()); await settle();
    s.requestDp(q(0, 0, { inpaint: false })); ws.answer(ws.lastDp()); await settle();
    s.requestDp({ rect: { y0: 0, y1: 2, x0: 0, x1: 1 }, poses: null, inpaint: true }); ws.answer(ws.lastDp()); await settle();
    expect(ws.dps()).toHaveLength(4);
    expect(log.dp.every((f) => !f.cached)).toBe(true);
    s.requestDp(q(0, 0, { poses: [1] }));
    expect(log.dp.at(-1)!.cached).toBe(true);
  });

  it("cached frames share the image and get fresh timing", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(3, 3));
    ws.answer(ws.lastDp(), 7, 4.5);
    await settle();
    const f = log.dp[0];
    expect(f.timing.requested).toBeLessThanOrEqual(f.timing.received);
    expect(f.timing.received).toBeLessThanOrEqual(f.timing.decoded);
    expect(perf.stats()["dp.server"].last).toBe(4.5);
    s.requestDp(q(3, 3));
    const c = log.dp[1];
    expect(c.image).toBe(f.image);
    expect(c.hist).toBe(f.hist);
    expect(c.timing.requested).toBe(c.timing.decoded);
  });

  it("a query equal to the one in flight joins it", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    s.requestDp(q(0, 1));
    s.requestDp(q(0, 0));                                  // back to the request in flight
    ws.answer(ws.lastDp());
    await settle();
    expect(xs(log)).toEqual([0]);
    expect(ws.dps()).toHaveLength(1);                      // (0, 1) dropped, (0, 0) not asked twice
  });

  it("clearCache empties the cache", async () => {
    const { s, ws } = live();
    s.requestDp(q(0, 0)); ws.answer(ws.lastDp()); await settle();
    s.clearCache();
    expect(s.cacheSize).toBe(0);
    s.requestDp(q(0, 0));
    expect(ws.dps()).toHaveLength(2);
  });

  it("cancelDp drops the pending query and makes answers on their way stale", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    s.requestDp(q(0, 1));
    s.cancelDp();
    ws.answer(ws.lastDp());
    await settle();
    expect(log.dp).toHaveLength(0);
    expect(ws.dps()).toHaveLength(1);
    s.requestDp(q(0, 0));
    expect(log.dp.at(-1)!.cached).toBe(true);
  });

  it("decodes sparse answers with the dataset's detector size", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    const payload = new Uint8Array(16);
    payload.set(new Uint8Array(new Uint32Array([5, 15]).buffer), 0);
    payload.set(new Uint8Array(new Float32Array([3, 4]).buffer), 8);
    ws.frame({ op: "dp", rid: ws.lastDp().rid, y0: 0, y1: 1, x0: 0, x1: 1, n: 1, total: 7, max: 4, ms: 1, enc: "sparse", nnz: 2, result: null }, payload);
    await settle();
    const img = log.dp[0].image;
    expect(img.length).toBe(16);
    expect([img[5], img[15], img[0]]).toEqual([3, 4, 0]);
    expect(log.dp[0].hist).toMatchObject({ n: 16, zeros: 14 });
  });
});

// ------------------------------------------------------------------ prefetch

describe("prefetch", () => {
  it("fills the cache while idle, one request at a time, without calling the dp handler", async () => {
    const { s, log, ws } = live();
    s.prefetch([q(1, 0), q(1, 1)]);
    expect(ws.dps().map((m) => m.y0 * 10 + m.x0)).toEqual([10]);
    ws.answer(ws.lastDp());
    await settle();
    expect(ws.dps()).toHaveLength(2);
    ws.answer(ws.lastDp());
    await settle();
    expect(log.dp).toHaveLength(0);
    s.requestDp(q(1, 1));
    expect(log.dp.at(-1)).toMatchObject({ cached: true, hdr: { y0: 1, x0: 1 } });
    expect(ws.dps()).toHaveLength(2);
  });

  it("is preempted by user requests and resumes afterwards", async () => {
    const { s, log, ws } = live();
    s.prefetch([q(1, 0), q(1, 1), q(1, 2)]);
    s.requestDp(q(5, 5));                                  // a prefetch is in flight: waits for it
    expect(ws.dps()).toHaveLength(1);
    ws.answer(ws.lastDp());
    expect(ws.lastDp()).toMatchObject({ y0: 5, x0: 5 });   // the user's query goes before the rest
    await settle();
    ws.answer(ws.lastDp());
    await settle();
    expect(xs(log)).toEqual([5]);
    expect(ws.lastDp()).toMatchObject({ y0: 1, x0: 1 });   // prefetch resumes
  });

  it("only starts while no user query is pending or in flight", async () => {
    const { s, ws } = live();
    s.requestDp(q(5, 5));
    s.prefetch([q(1, 0)]);
    expect(ws.dps()).toHaveLength(1);
    ws.answer(ws.lastDp());
    expect(ws.lastDp()).toMatchObject({ y0: 1, x0: 0 });
  });

  it("a user query equal to the prefetch in flight joins it and is delivered", async () => {
    const { s, log, ws } = live();
    s.prefetch([q(1, 0), q(1, 1)]);
    s.requestDp(q(1, 0));
    ws.answer(ws.lastDp());
    await settle();
    expect(log.dp.map((f) => [f.hdr.y0, f.hdr.x0, f.cached])).toEqual([[1, 0, false]]);
    expect(ws.dps()).toHaveLength(2);                      // then (1, 1)
  });

  it("replaces the previous list and skips cached and duplicate queries", async () => {
    const { s, ws } = live();
    s.requestDp(q(0, 0)); ws.answer(ws.lastDp()); await settle();
    s.prefetch([q(1, 0), q(1, 1)]);                        // (1, 0) in flight
    s.prefetch([q(0, 0), q(2, 2), q(2, 2), q(3, 3)]);
    ws.answer(ws.lastDp()); await settle();
    ws.answer(ws.lastDp()); await settle();
    ws.answer(ws.lastDp()); await settle();
    expect(ws.dps().map((m) => [m.y0, m.x0])).toEqual([[0, 0], [1, 0], [2, 2], [3, 3]]);
  });

  it("prefetch errors are silent and do not block the queue", async () => {
    const { s, log, ws } = live();
    s.prefetch([q(1, 0), q(1, 1)]);
    ws.error(ws.lastDp().rid);
    expect(ws.lastDp()).toMatchObject({ y0: 1, x0: 1 });
    expect(log.error).toEqual([]);
  });

  it("a prefetch lost with the connection is asked again after reconnecting", () => {
    const { s, ws } = live();
    s.prefetch([q(1, 0)]);
    ws.drop();
    vi.advanceTimersByTime(RETRY_MS);
    FakeWS.last().accept();
    expect(FakeWS.last().lastDp()).toMatchObject({ y0: 1, x0: 0 });
  });
});

// ------------------------------------------------------------------ errors

describe("errors", () => {
  it("an error for the DP in flight is reported and unblocks the queue", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    s.requestDp(q(0, 1));
    ws.error(ws.lastDp().rid, "IndexError: out of range");
    expect(log.error).toEqual([{ op: "error", rid: 1, message: "IndexError: out of range" }]);
    expect(ws.lastDp()).toMatchObject({ x0: 1 });
    expect(log.status.at(-1)!.state).toBe("live");
  });

  it("an error without rid is reported and unblocks a DP in flight", () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    s.requestDp(q(0, 1));
    ws.error(null, "JSONDecodeError");
    expect(log.error).toHaveLength(1);
    expect(ws.dps()).toHaveLength(2);
  });

  it("errors of superseded requests are dropped", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    ws.error(77);
    expect(log.error).toEqual([]);
    s.requestDp(q(0, 1));
    expect(ws.dps()).toHaveLength(1);                      // still waiting for the request in flight
  });

  it("an undecodable DP frame is reported as an error", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    ws.frame({ op: "dp", rid: ws.lastDp().rid, y0: 0, y1: 1, x0: 0, x1: 1, n: 1, total: 0, max: 0, ms: 1, enc: "dense", result: null },
             new Float32Array(3));
    await settle();
    expect(log.dp).toEqual([]);
    expect(log.error[0].message).toMatch(/could not be decoded/);
  });
});

// ------------------------------------------------------------------ virtual images

describe("virtual images", () => {
  it("sends the job and delivers its progress and final frames (final frames with histograms)", async () => {
    const { s, log, ws } = live();
    const rid = s.requestVirtual([RING, DISK], true);
    expect(ws.sent.at(-1)).toEqual({ op: "virtual", rid, dets: [RING, DISK], inpaint: true, keep: false });
    ws.virtual(rid, false, 2, 1);
    ws.virtual(rid, true, 2, 3);
    ws.virtual(rid, false, 2, 9);                          // after the final frame: dropped
    await settle();
    expect(log.virtual.map((f) => [f.hdr.final, f.images.length, f.images[1][0], !!f.hists])).toEqual([
      [false, 2, 1, false], [true, 2, 3, true]]);
    expect(log.virtual[1].hists![0]).toMatchObject({ lo: 3, hi: 3, n: 4 });
  });

  it("a new job drops the frames of the old one", async () => {
    const { s, log, ws } = live();
    const a = s.requestVirtual([RING], false);
    ws.virtual(a, false, 1, 1);
    await settle();
    const b = s.requestVirtual([DISK], false);
    expect(b).toBeGreaterThan(a);
    ws.virtual(a, false, 1, 2);
    ws.virtual(b, false, 1, 3);
    await settle();
    expect(log.virtual.map((f) => f.hdr.rid)).toEqual([a, b]);
  });

  it("frames of a job replaced while they decode are dropped", async () => {
    const { s, log, ws } = live();
    const a = s.requestVirtual([RING], false);
    ws.virtual(a, true);
    s.requestVirtual([DISK], false);
    await settle();
    expect(log.virtual).toEqual([]);
  });

  it("cancelVirtual sends cancel and drops later frames", async () => {
    const { s, log, ws } = live();
    const a = s.requestVirtual([RING], false);
    s.cancelVirtual();
    expect(ws.sent.at(-1)).toEqual({ op: "cancel" });
    ws.virtual(a, false);
    await settle();
    expect(log.virtual).toEqual([]);
  });

  it("previews: one in flight, the newest waits; an exact job overrides them", async () => {
    const { s, log, ws } = live();
    const jobs = () => ws.sent.filter((m) => m.op === "virtual");
    const a = s.requestPreview([RING], true);
    s.requestPreview([RING], true);
    const c = s.requestPreview([DISK], true);
    expect(jobs()).toEqual([{ op: "virtual", rid: a, dets: [RING], inpaint: true, keep: false, preview: true }]);
    ws.preview(a);
    expect(jobs().map((m) => m.rid)).toEqual([a, c]);              // the one in between is skipped
    await settle();
    expect(log.virtual.map((f) => f.hdr.rid)).toEqual([a]);        // shown although a newer one is on its way
    s.requestPreview([RING], true);
    const e = s.requestVirtual([DISK], true);
    expect(jobs().map((m) => m.rid)).toEqual([a, c, e]);
    ws.preview(c);
    ws.virtual(e, true);
    await settle();
    expect(log.virtual.map((f) => f.hdr.rid)).toEqual([a, e]);
    expect(jobs().length).toBe(3);
  });

  it("a coarse image is enlarged to the scan grid", async () => {
    const { s, log, ws } = live();
    ws.preview(s.requestPreview([RING], true), [3, 5], 2, [1, 2, 3, 4, 5, 6]);
    await settle();
    expect(Array.from(log.virtual[0].images[0])).toEqual([1, 1, 2, 2, 3, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6]);
    expect(log.virtual[0].hists).toBeUndefined();
  });

  it("keep and drop go to the server; kept is reported", () => {
    const { s, log, ws } = live();
    const rid = s.keep(7);
    expect(ws.sent.at(-1)).toEqual({ op: "keep", rid, image: 7 });
    ws.frame({ op: "kept", rid: ws.sent.at(-1).rid, layers: ["virtual_1_0"], names: ["v"] });
    expect(log.kept.map((h) => h.layers)).toEqual([["virtual_1_0"]]);
    s.drop("virtual_1_0");
    expect(ws.sent.at(-1)).toMatchObject({ op: "drop", layer: "virtual_1_0" });
    ws.error(ws.sent.at(-1).rid, "ValueError: not a kept virtual image");       // gone already: what was wanted
    expect(log.error).toEqual([]);
    const again = s.keep(7);
    ws.error(again, "ValueError: no finished virtual image to keep");
    expect(log.error.map((e) => e.rid)).toEqual([again]);
  });

  it("CoM maps are the same kind of job; a calibration is answered or refused", async () => {
    const { s, log, ws } = live(), com = { maps: ["icom" as const], highpass: 20 };
    const rid = s.requestVirtual(com, false);
    expect(ws.sent.at(-1)).toEqual({ op: "virtual", rid, com, inpaint: false, keep: false });
    s.setCalib({ rotation_deg: 12, flip: null });
    const asked = ws.sent.at(-1) as { rid: number };
    expect(asked).toEqual({ op: "calib", rid: rid + 1, set: { rotation_deg: 12, flip: null } });
    ws.frame({ op: "calib", rid: asked.rid, calib: META.calib });
    expect(log.calib.map((h) => h.calib)).toEqual([META.calib]);
    ws.error(asked.rid, "late");                             // answered already
    s.setCalib({ ht_kv: -1 });
    ws.error(rid + 2, "ConfigError: calib: ht_kv");
    expect(log.error.map((e) => e.message)).toEqual(["ConfigError: calib: ht_kv"]);
  });

  it("checks the number of detectors", () => {
    const { s } = live();
    expect(() => s.requestVirtual([], true)).toThrow(RangeError);
    expect(() => s.requestVirtual(Array(9).fill(RING), true)).toThrow(RangeError);
    expect(() => s.requestVirtual(Array(8).fill(RING), true)).not.toThrow();
  });

  it("a job requested before the connection opens is sent once it is open", () => {
    const { s, ws } = make();
    const rid = s.requestVirtual([RING], true);
    ws.accept();
    expect(ws.sent).toEqual([{ op: "hello", protocol: 1, accept: ["u2"] }, { op: "virtual", rid, dets: [RING], inpaint: true, keep: false }]);
  });

  it("errors: the current job's error is reported and ends it; an older job's error is dropped", async () => {
    const { s, log, ws } = live();
    const a = s.requestVirtual([RING], true);
    const b = s.requestVirtual([DISK], true);
    ws.error(a, "ValueError: ring detector needs 'r1'");
    expect(log.error).toEqual([]);
    ws.error(b, "ValueError: unknown detector");
    expect(log.error.map((e) => e.rid)).toEqual([b]);
    ws.virtual(b, false);
    await settle();
    expect(log.virtual).toEqual([]);
  });

  it("a lost connection fails the running job", () => {
    const { s, log, ws } = live();
    const rid = s.requestVirtual([RING], true);
    ws.drop(1006);
    expect(log.error).toEqual([{ op: "error", rid, message: expect.stringMatching(/connection lost/) }]);
    vi.advanceTimersByTime(RETRY_MS);
    FakeWS.last().accept();
    expect(FakeWS.last().sent.filter((m) => m.op === "virtual")).toEqual([]);    // not restarted
  });
});

// ------------------------------------------------------------------ close

describe("close", () => {
  it("no callbacks after close(), even for frames already decoding", async () => {
    const { s, log, ws } = live();
    s.requestDp(q(0, 0));
    const rid = s.requestVirtual([RING], true);
    ws.answer(ws.lastDp());
    ws.virtual(rid, true);
    const n = log.status.length;
    s.close();
    await settle();
    expect(log.dp).toEqual([]);
    expect(log.virtual).toEqual([]);
    expect(log.status.length).toBe(n);
    expect(s.state).toBe("closed");
    expect(ws.closedWith).toBe(1000);
    expect([ws.onmessage, ws.onclose, ws.onopen]).toEqual([null, null, null]);
  });

  it("cancels a running virtual job before closing", () => {
    const { s, ws } = live();
    s.requestVirtual([RING], true);
    s.close();
    expect(ws.sent.at(-1)).toEqual({ op: "cancel" });
  });

  it("stops reconnecting and ignores later calls", () => {
    const { s, log, ws } = live();
    ws.drop(1006);
    s.close();
    vi.advanceTimersByTime(10 * RETRY_MS);
    expect(FakeWS.all).toHaveLength(1);
    s.requestDp(q(0, 0));
    s.prefetch([q(0, 1)]);
    s.cancelVirtual();
    s.close();
    expect(log.status.at(-1)!.state).toBe("retrying");      // "closed" is never reported
  });

  it("close while connecting closes the socket without callbacks", () => {
    const { s, log, ws } = make();
    s.close();
    expect(ws.closedWith).toBe(1000);
    ws.accept();                                           // handlers detached
    expect(states(log)).toEqual(["connecting"]);
  });
});
