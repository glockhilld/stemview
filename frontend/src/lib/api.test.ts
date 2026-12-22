import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  apiUrl, Decoder, fetchDatasets, fetchDetector, fetchInfo, fetchLayer, fetchOverlay, HttpError, setApiOrigin, wsUrl,
} from "./api";
import { decodeFrame, encodeFrame, type DecodedDp } from "./decode";
import { histogram } from "./histogram";

// ------------------------------------------------------------------ fetch stub

type Route = { status?: number; body: BodyInit | object; headers?: Record<string, string> };
let routes: Record<string, Route>;
let calls: { url: string; signal?: AbortSignal | null }[];

beforeEach(() => {
  routes = {};
  calls = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, signal: init?.signal });
    init?.signal?.throwIfAborted();
    const r = routes[url];
    if (!r) return new Response("<html><title>404: Not Found</title><body>404: Not Found</body></html>", { status: 404 });
    const body = r.body instanceof ArrayBuffer || typeof r.body === "string" ? r.body : JSON.stringify(r.body);
    return new Response(body as BodyInit, { status: r.status ?? 200, headers: r.headers });
  }));
});
afterEach(() => { vi.unstubAllGlobals(); setApiOrigin(""); });

const f32 = (a: number[]) => new Float32Array(a).buffer;

describe("REST", () => {
  it("info, datasets and overlay as JSON from /api/v1", async () => {
    routes["/api/v1/info"] = { body: { name: "stemview", version: "0.2.0", protocol: 1, readers: [], plugins: [] } };
    routes["/api/v1/datasets/"] = { body: [{ id: "a" }] };
    routes["/api/v1/datasets/a%2Fb/overlay"] = { body: [{ kind: "marker", cy: 1, cx: 2, shape: "dot", group: "g", style: "fg" }] };
    expect((await fetchInfo()).protocol).toBe(1);
    expect(await fetchDatasets()).toEqual([{ id: "a" }]);
    const ctl = new AbortController();
    expect((await fetchOverlay("a/b", ctl.signal))[0].kind).toBe("marker");
    expect(calls.at(-1)!.signal).toBe(ctl.signal);
  });

  it("fetchLayer: X-Shape / X-Range headers, float32 data, histogram", async () => {
    const vals = [0.5, -1, NaN, 2, 0, 3];
    routes["/api/v1/datasets/ds%201/layers/e%20xx"] = {
      body: f32(vals), headers: { "X-Shape": "[2, 3]", "X-Range": "[-0.99, 2.98]" },
    };
    const L = await fetchLayer("ds 1", "e xx");
    expect([L.height, L.width]).toEqual([2, 3]);
    expect(L.range).toEqual([-0.99, 2.98]);
    expect(Array.from(L.data)).toEqual(vals);
    expect(L.hist).toEqual(histogram(new Float32Array(vals)));
    expect(L.hist).toMatchObject({ log: false, nan: 1, n: 5, zeros: 1 });
  });

  it("fetchLayer: errors carry the HTTP status and body; bad headers and sizes are errors", async () => {
    const e = await fetchLayer("ds", "nope").catch((x) => x);
    expect(e).toBeInstanceOf(HttpError);
    expect(e.status).toBe(404);
    expect(e.body).toContain("404: Not Found");
    expect(e.message).toBe("GET /api/v1/datasets/ds/layers/nope: 404 404: Not Found 404: Not Found");
    routes["/api/v1/datasets/ds/layers/a"] = { body: f32([1, 2]), headers: { "X-Range": "[0, 1]" } };
    await expect(fetchLayer("ds", "a")).rejects.toThrow(/X-Shape/);
    routes["/api/v1/datasets/ds/layers/b"] = { body: f32([1, 2, 3]), headers: { "X-Shape": "[2, 2]", "X-Range": "[0, 1]" } };
    await expect(fetchLayer("ds", "b")).rejects.toThrow(/3 values, X-Shape 2x2/);
    routes["/api/v1/datasets/ds/layers/c"] = { body: new ArrayBuffer(7), headers: { "X-Shape": "[1, 2]", "X-Range": "[0, 1]" } };
    await expect(fetchLayer("ds", "c")).rejects.toThrow(/not a float32 array/);
    routes["/api/v1/info"] = { status: 500, body: "Traceback: boom" };
    await expect(fetchInfo()).rejects.toMatchObject({ status: 500, body: "Traceback: boom" });
  });

  it("fetchLayer passes the AbortSignal and rejects once aborted", async () => {
    routes["/api/v1/datasets/ds/layers/a"] = { body: f32([1, 2]), headers: { "X-Shape": "[1, 2]", "X-Range": "[0, 1]" } };
    const ctl = new AbortController();
    const p = fetchLayer("ds", "a", ctl.signal);
    expect(calls[0].signal).toBe(ctl.signal);
    ctl.abort();
    await expect(p).rejects.toMatchObject({ name: "AbortError" });
    await expect(fetchLayer("ds", "a", ctl.signal)).rejects.toMatchObject({ name: "AbortError" });
  });

  it("fetchDetector: float32 PACBED then uint8 mask, sizes from sig", async () => {
    const pac = new Float32Array([0, 1, 5, 100, 0, 0]), mask = new Uint8Array([0, 1, 2, 0, 0, 1]);
    const buf = new Uint8Array(30);
    buf.set(new Uint8Array(pac.buffer), 0);
    buf.set(mask, 24);
    const fit = { ok: true, centre: [0.5, 1], radius: 1 }, detectors = [{ name: "BF", det: { kind: "disk", cy: 0.5, cx: 1, r1: 1 } }];
    routes["/api/v1/datasets/ds/detector"] = { body: buf.buffer, headers: {
      "X-Frames": "[3,9]", "X-Fit": JSON.stringify(fit), "X-Detectors": JSON.stringify(detectors) } };
    const d = await fetchDetector("ds", [2, 3]);
    expect(Array.from(d.pacbed)).toEqual(Array.from(pac));
    expect(Array.from(d.mask)).toEqual(Array.from(mask));
    expect(d.hist).toEqual(histogram(pac));
    expect([d.frames, d.fit, d.detectors]).toEqual([[3, 9], fit, detectors]);
    await expect(fetchDetector("ds", [3, 3])).rejects.toThrow(/expected 45/);
  });

  it("setApiOrigin: absolute URLs for REST and the WebSocket", () => {
    expect(apiUrl("/info")).toBe("/api/v1/info");
    expect(wsUrl("a b")).toBe(`ws://${location.host}/api/v1/datasets/a%20b/ws`);
    setApiOrigin("http://127.0.0.1:9123/");
    expect(apiUrl("/info")).toBe("http://127.0.0.1:9123/api/v1/info");
    expect(wsUrl("x")).toBe("ws://127.0.0.1:9123/api/v1/datasets/x/ws");
    setApiOrigin("https://example.org");
    expect(wsUrl("x")).toBe("wss://example.org/api/v1/datasets/x/ws");
  });
});

// ------------------------------------------------------------------ decoder (worker client)

class FakeWorker {
  static last: FakeWorker;
  onmessage: ((e: { data: unknown }) => void) | null = null;
  onerror: ((e: { message: string }) => void) | null = null;
  posted: { msg: any; transfer: Transferable[] }[] = [];
  terminated = false;
  constructor(readonly url: URL, readonly opts: WorkerOptions) { FakeWorker.last = this; }
  postMessage(msg: any, transfer: Transferable[]) { this.posted.push({ msg, transfer }); }
  terminate() { this.terminated = true; }
  // worker side
  ready() { this.onmessage!({ data: { ready: true } }); }
  reply(i: number) {
    const { msg } = this.posted[i];
    const ok = msg.op === "frame" ? decodeFrame(msg.buf, msg.sig) : { data: msg.data, hist: histogram(msg.data) };
    this.onmessage!({ data: { id: msg.id, ok } });
  }
}

const dpFrame = (v: number) => encodeFrame(
  { op: "dp", rid: v, y0: 0, y1: 1, x0: 0, x1: 1, n: 1, total: 4 * v, max: v, ms: 0, enc: "dense", result: null },
  new Float32Array(4).fill(v));

describe("Decoder", () => {
  it("decodes inline without Worker support", async () => {
    vi.stubGlobal("Worker", undefined);
    const d = new Decoder();
    expect(d.threaded).toBe(false);
    expect(((await d.decode(dpFrame(3), [2, 2])) as DecodedDp).image[0]).toBe(3);
    const { data, hist } = await d.histogram(new Float32Array([1, 2]));
    expect(Array.from(data)).toEqual([1, 2]);
    expect(hist.n).toBe(2);
  });

  it("starts a module worker, decodes inline until it is ready, then transfers jobs to it", async () => {
    vi.stubGlobal("Worker", FakeWorker);
    const d = new Decoder(), w = FakeWorker.last;
    expect(w.url.pathname).toMatch(/decode\.worker\.ts$/);
    expect(w.opts).toEqual({ type: "module" });
    expect(((await d.decode(dpFrame(1), [2, 2])) as DecodedDp).image[0]).toBe(1);
    expect(w.posted).toHaveLength(0);
    w.ready();
    expect(d.threaded).toBe(true);
    const buf = dpFrame(2);
    const p1 = d.decode(buf, [2, 2]), p2 = d.decode(dpFrame(5), [2, 2]);
    expect(w.posted[0].msg).toMatchObject({ id: 1, op: "frame", sig: [2, 2] });
    expect(w.posted[0].transfer).toEqual([buf]);
    w.reply(0); w.reply(1);
    expect(((await p1) as DecodedDp).image[0]).toBe(2);
    expect(((await p2) as DecodedDp).image[0]).toBe(5);
  });

  it("histogram jobs transfer an array that owns its buffer (views are copied first)", async () => {
    vi.stubGlobal("Worker", FakeWorker);
    const d = new Decoder(), w = FakeWorker.last;
    w.ready();
    const big = new Float32Array([9, 1, 2, 3]), view = big.subarray(1);
    const p = d.histogram(view);
    const sent = w.posted[0];
    expect(sent.msg.op).toBe("hist");
    expect(sent.transfer[0]).not.toBe(big.buffer);
    expect(Array.from(sent.msg.data)).toEqual([1, 2, 3]);
    w.reply(0);
    expect((await p).hist.n).toBe(3);
  });

  it("worker errors reject the job; a dead worker fails its jobs and decoding continues inline", async () => {
    vi.stubGlobal("Worker", FakeWorker);
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const d = new Decoder(), w = FakeWorker.last;
    w.ready();
    const p1 = d.decode(new ArrayBuffer(1));
    w.onmessage!({ data: { id: 1, err: "frame of 1 bytes has no header" } });
    await expect(p1).rejects.toThrow(/no header/);
    const p2 = d.decode(dpFrame(1), [2, 2]);
    w.onerror!({ message: "boom" });
    await expect(p2).rejects.toThrow(/decode worker failed: boom/);
    expect(w.terminated).toBe(true);
    expect(d.threaded).toBe(false);
    expect(((await d.decode(dpFrame(4), [2, 2])) as DecodedDp).image[0]).toBe(4);
  });
});
