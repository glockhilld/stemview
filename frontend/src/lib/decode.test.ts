import { afterEach, describe, expect, it, vi } from "vitest";
import { decodeFrame, encodeFrame, peekHeader, transferables, type DecodedDp, type DecodedVirtual } from "./decode";
import { histogram } from "./histogram";
import type { DpHeader, ErrorHeader, HelloHeader } from "./protocol";

// Frames made by the server's own pack() (stemview.server.pack, Python json.dumps: ", " / ": " separators,
// ensure_ascii), base64. Sparse DP on a 4x5 detector with a non-ASCII table label; dense DP 4x5; final virtual
// frame of 2 images of 2x3; hello; error with rid null.
const GOLDEN = {
  sparse: "TAEAAHsib3AiOiAiZHAiLCAicmlkIjogMywgInkwIjogMSwgInkxIjogMiwgIngwIjogNCwgIngxIjogNSwgIm4iOiAxLCAidG90YWwiOiAxMDAwMDMuNSwgIm1heCI6IDEwMDAwMC4wLCAibXMiOiAwLjQsICJyZXN1bHQiOiB7InByaW1zIjogW10sICJ0YWJsZXMiOiBbeyJraW5kIjogImt2IiwgInRpdGxlIjogInN0cmFpbiIsICJub3RlIjogbnVsbCwgInJvd3MiOiBbeyJsYWJlbCI6ICJcdTAzYjV4eCIsICJ2YWx1ZSI6IDAuNDIsICJ1bml0IjogIiUiLCAiZGlnaXRzIjogMiwgInNpZ25lZCI6IHRydWUsICJ3YXJuIjogZmFsc2V9XX1dfSwgImVuYyI6ICJzcGFyc2UiLCAibm56IjogM30gAAAAAAcAAAATAAAAAACAPwAAIEAAUMNH",
  dense: "iAAAAHsib3AiOiAiZHAiLCAicmlkIjogNCwgInkwIjogMCwgInkxIjogMiwgIngwIjogMCwgIngxIjogMywgIm4iOiA2LCAidG90YWwiOiA5NS4wLCAibWF4IjogOS41LCAibXMiOiAxLjIsICJyZXN1bHQiOiBudWxsLCAiZW5jIjogImRlbnNlIn0AAAAAAAAAPwAAgD8AAMA/AAAAQAAAIEAAAEBAAABgQAAAgEAAAJBAAACgQAAAsEAAAMBAAADQQAAA4EAAAPBAAAAAQQAACEEAABBBAAAYQQ==",
  virtual: "/AAAAHsib3AiOiAidmlydHVhbCIsICJyaWQiOiA3LCAiayI6IDIsICJkb25lIjogMiwgInRvdGFsIjogMiwgImZpbmFsIjogdHJ1ZSwgInNoYXBlIjogWzIsIDNdLCAicmFuZ2VzIjogW1swLjAsIDUuMF0sIFs2LjAsIDExLjBdXSwgImxheWVycyI6IFsidmlydHVhbF8xXzAiLCAidmlydHVhbF8xXzEiXSwgIm5hbWVzIjogWyJ2aXJ0dWFsOiByaW5nIDAtNSBweCIsICJ2aXJ0dWFsOiBkaXNrIHIgMyBweCBAKDEsMSkiXSwgInNlY29uZHMiOiAwLjF9IAAAAAAAAIA/AAAAQAAAQEAAAIBAAACgQAAAwEAAAOBAAAAAQQAAEEEAACBBAAAwQQ==",
  hello: "NAAAAHsib3AiOiAiaGVsbG8iLCAicHJvdG9jb2wiOiAxLCAidmVyc2lvbiI6ICIwLjIuMCJ9ICA=",
  error: "PAAAAHsib3AiOiAiZXJyb3IiLCAicmlkIjogbnVsbCwgIm1lc3NhZ2UiOiAiVmFsdWVFcnJvcjogYmFkIn0gIA==",
};

function b64(s: string): ArrayBuffer {
  const bin = atob(s), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}
const bytes = (b: ArrayBuffer) => Array.from(new Uint8Array(b));
const SIG: [number, number] = [4, 5];

describe("decodeFrame on frames from the server's pack()", () => {
  it("sparse DP: u32 indices then f32 values, made dense; histogram; unicode header", () => {
    const d = decodeFrame(b64(GOLDEN.sparse), SIG) as DecodedDp;
    expect(d.hdr).toMatchObject({ op: "dp", rid: 3, y0: 1, y1: 2, x0: 4, x1: 5, n: 1, enc: "sparse", nnz: 3, ms: 0.4 });
    expect(d.hdr.result!.tables[0]).toMatchObject({ kind: "kv", rows: [{ label: "εxx", value: 0.42 }] });
    const want = new Float32Array(20);
    want[0] = 1; want[7] = 2.5; want[19] = 1e5;
    expect(d.image).toEqual(want);
    expect(d.hist).toMatchObject({ n: 20, zeros: 17, nan: 0, log: true, lo: 1, hi: 1e5 });
    expect(d.hist).toEqual(histogram(want));
  });

  it("u2 DPs (clients that accept them): sparse u32 indices + u16 values, dense u16; decoded to float32", () => {
    // frames made by the server's pack() with dp_values(..., accept={"u2"})
    const U2_SPARSE = "rAAAAHsib3AiOiAiZHAiLCAicmlkIjogNSwgInkwIjogMCwgInkxIjogMSwgIngwIjogMCwgIngxIjogMSwgIm4iOiAxLCAidG90YWwiOiA2NTUzOC4wLCAibWF4IjogNjU1MzUuMCwgIm1zIjogMC4yLCAicmVzdWx0IjogbnVsbCwgImVuYyI6ICJzcGFyc2UiLCAibm56IjogMywgImR0eXBlIjogInUyIn0gICAAAAAABwAAABMAAAABAAIA//8=";
    const U2_DENSE = "nAAAAHsib3AiOiAiZHAiLCAicmlkIjogNiwgInkwIjogMCwgInkxIjogMiwgIngwIjogMCwgIngxIjogMiwgIm4iOiA0LCAidG90YWwiOiAxOTAuMCwgIm1heCI6IDE5LjAsICJtcyI6IDAuMywgInJlc3VsdCI6IG51bGwsICJlbmMiOiAiZGVuc2UiLCAiZHR5cGUiOiAidTIifSAgIAAAAQACAAMABAAFAAYABwAIAAkACgALAAwADQAOAA8AEAARABIAEwA=";
    const sp = decodeFrame(b64(U2_SPARSE), SIG) as DecodedDp;
    expect(sp.hdr).toMatchObject({ enc: "sparse", nnz: 3, dtype: "u2" });
    const want = new Float32Array(20);
    want[0] = 1; want[7] = 2; want[19] = 65535;
    expect(sp.image).toEqual(want);
    expect(sp.hist).toEqual(histogram(want));
    const de = decodeFrame(b64(U2_DENSE), SIG) as DecodedDp;
    expect(de.hdr).toMatchObject({ enc: "dense", dtype: "u2" });
    expect(Array.from(de.image)).toEqual(Array.from({ length: 20 }, (_, i) => i));
    expect(de.image).toBeInstanceOf(Float32Array);
    expect(() => decodeFrame(encodeFrame({ op: "dp", rid: 1, enc: "dense", dtype: "f8" }, new Uint8Array(8)), [1, 1]))
      .toThrow("unknown dtype");
    expect(() => decodeFrame(encodeFrame({ op: "dp", rid: 1, enc: "sparse", nnz: 2, dtype: "u2" }, new Uint8Array(16)), SIG))
      .toThrow("expected 12");
  });

  it("dense DP: sy*sx f32, in a buffer of its own", () => {
    const d = decodeFrame(b64(GOLDEN.dense), SIG) as DecodedDp;
    expect(d.hdr).toMatchObject({ op: "dp", rid: 4, enc: "dense", result: null, total: 95 });
    expect(Array.from(d.image)).toEqual(Array.from({ length: 20 }, (_, i) => i * 0.5));
    expect(d.image.byteOffset).toBe(0);
    expect(d.image.buffer.byteLength).toBe(80);
    expect(d.hist.zeros).toBe(1);
    expect(decodeFrame(b64(GOLDEN.dense)).hdr.op).toBe("dp");        // sig is optional for dense frames
  });

  it("virtual: k images of ny*nx; histograms on final frames", () => {
    const d = decodeFrame(b64(GOLDEN.virtual)) as DecodedVirtual;
    expect(d.hdr).toMatchObject({ op: "virtual", rid: 7, k: 2, final: true, shape: [2, 3], layers: ["virtual_1_0", "virtual_1_1"] });
    expect(d.images.map((a) => Array.from(a))).toEqual([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]]);
    expect(d.hists!.map((h) => [h.lo, h.hi, h.n])).toEqual([[1, 5, 6], [6, 11, 6]]);
    expect((decodeFrame(b64(GOLDEN.virtual), undefined, { virtualHists: false }) as DecodedVirtual).hists).toBeUndefined();
  });

  it("hello and error: header only", () => {
    expect(decodeFrame(b64(GOLDEN.hello)).hdr).toEqual({ op: "hello", protocol: 1, version: "0.2.0" } satisfies HelloHeader);
    expect(decodeFrame(b64(GOLDEN.error)).hdr).toEqual({ op: "error", rid: null, message: "ValueError: bad" } satisfies ErrorHeader);
  });

  it("encodeFrame reproduces pack() byte for byte", () => {
    const hello = '{"op": "hello", "protocol": 1, "version": "0.2.0"}';
    expect(bytes(encodeFrame(hello))).toEqual(bytes(b64(GOLDEN.hello)));
    const g = b64(GOLDEN.sparse), { offset } = peekHeader(g);
    const text = new TextDecoder().decode(new Uint8Array(g, 4, offset - 4)).trimEnd()
      .replace(/\\u03b5/, "ε");                                     // encodeFrame escapes it again
    expect(bytes(encodeFrame(text, g.slice(offset)))).toEqual(bytes(g));
    const v = b64(GOLDEN.virtual), pv = peekHeader(v);
    const vt = new TextDecoder().decode(new Uint8Array(v, 4, pv.offset - 4)).trimEnd();
    expect(bytes(encodeFrame(vt, new Float32Array(v.slice(pv.offset))))).toEqual(bytes(v));
  });
});

describe("decodeFrame layout and errors", () => {
  const dpHdr = (extra: Partial<DpHeader>): DpHeader => ({
    op: "dp", rid: 1, y0: 0, y1: 1, x0: 0, x1: 1, n: 1, total: 0, max: 0, ms: 0, enc: "dense", result: null, ...extra,
  });

  it("accepts every header length (padding 0..3) and aligns the payload", () => {
    for (let pad = 0; pad < 8; pad++) {
      const hdr = { ...dpHdr({ enc: "dense" }), note: "x".repeat(pad) };
      const buf = encodeFrame(hdr, new Float32Array([1, 2, 3, 4]));
      const { offset } = peekHeader(buf);
      expect(offset % 4).toBe(0);
      expect(new DataView(buf).getUint32(0, true)).toBe(offset - 4);
      expect(Array.from((decodeFrame(buf, [2, 2]) as DecodedDp).image)).toEqual([1, 2, 3, 4]);
    }
  });

  it("round-trips a 512x512 sparse DP", () => {
    const sig: [number, number] = [512, 512], img = new Float32Array(512 * 512);
    for (let i = 0; i < 5000; i++) img[(i * 7919) % img.length] = 1 + (i % 50);
    const idx: number[] = [], val: number[] = [];
    img.forEach((v, i) => { if (v) { idx.push(i); val.push(v); } });
    const payload = new Uint8Array(8 * idx.length);
    payload.set(new Uint8Array(new Uint32Array(idx).buffer), 0);
    payload.set(new Uint8Array(new Float32Array(val).buffer), 4 * idx.length);
    const d = decodeFrame(encodeFrame(dpHdr({ enc: "sparse", nnz: idx.length }), payload), sig) as DecodedDp;
    expect(d.image).toEqual(img);
    expect(d.hist).toEqual(histogram(img));
  });

  it("rejects malformed frames", () => {
    expect(() => decodeFrame(new ArrayBuffer(2))).toThrow(/no header/);
    const big = new ArrayBuffer(8);
    new DataView(big).setUint32(0, 100, true);
    expect(() => decodeFrame(big)).toThrow(/exceeds/);
    expect(() => decodeFrame(encodeFrame({ x: 1 }))).toThrow(/no op/);
    expect(() => decodeFrame(encodeFrame({ op: "nope" }))).toThrow(/unknown frame op/);
    const sparse = encodeFrame(dpHdr({ enc: "sparse", nnz: 1 }), new Uint32Array([3, 0]));
    expect(() => decodeFrame(sparse)).toThrow(/sig/);
    expect(() => decodeFrame(encodeFrame(dpHdr({ enc: "sparse", nnz: 2 }), new Uint32Array([3, 0])), [2, 2])).toThrow(/expected 16/);
    expect(() => decodeFrame(encodeFrame(dpHdr({ enc: "sparse", nnz: 1 }), new Uint32Array([9, 0])), [2, 2])).toThrow(/outside/);
    expect(() => decodeFrame(encodeFrame(dpHdr({ enc: "dense" }), new Float32Array(3)), [2, 2])).toThrow(/detector 2x2/);
    expect(() => decodeFrame(encodeFrame({ ...dpHdr({}), enc: "zip" }, new Float32Array(4)), [2, 2])).toThrow(/encoding/);
    const v = { op: "virtual", rid: 1, k: 2, done: 1, total: 2, final: false, shape: [2, 2], ranges: [[0, 1], [0, 1]] };
    expect(() => decodeFrame(encodeFrame(v, new Float32Array(7)))).toThrow(/expected 32/);
  });

  it("progress virtual frames carry no histograms", () => {
    const v = { op: "virtual", rid: 1, k: 1, done: 1, total: 2, final: false, shape: [2, 2], ranges: [[0, 1]] };
    const d = decodeFrame(encodeFrame(v, new Float32Array([1, 2, 0, 0]))) as DecodedVirtual;
    expect(d.hists).toBeUndefined();
    expect(Array.from(d.images[0])).toEqual([1, 2, 0, 0]);
  });

  it("transferables lists each buffer once", () => {
    const d = decodeFrame(b64(GOLDEN.virtual)) as DecodedVirtual;
    const t = transferables(d);
    expect(t).toContain(d.images[0].buffer);
    expect(t.length).toBe(1 + d.hists!.length);                  // both images share the frame buffer
    const dp = decodeFrame(b64(GOLDEN.sparse), SIG) as DecodedDp;
    expect(transferables(dp)).toEqual([dp.image.buffer, dp.hist.counts.buffer]);
  });
});

describe("decode worker", () => {
  afterEach(() => { vi.unstubAllGlobals(); vi.resetModules(); });

  it("decodes frames and histograms, transfers the buffers, reports errors, says ready", async () => {
    const posted: { msg: any; transfer: Transferable[] }[] = [];
    const fake = { onmessage: null as null | ((e: { data: unknown }) => void),
                   postMessage: (msg: unknown, transfer: Transferable[]) => posted.push({ msg, transfer }) };
    vi.stubGlobal("self", fake);
    await import("./decode.worker");
    expect(posted[0].msg).toEqual({ ready: true });

    fake.onmessage!({ data: { id: 1, op: "frame", buf: b64(GOLDEN.sparse), sig: SIG } });
    const r1 = posted[1];
    expect(r1.msg.id).toBe(1);
    expect(r1.msg.ok.image[19]).toBe(1e5);
    expect(r1.transfer).toEqual([r1.msg.ok.image.buffer, r1.msg.ok.hist.counts.buffer]);

    const data = new Float32Array([0, 1, 2, -1]);
    fake.onmessage!({ data: { id: 2, op: "hist", data } });
    expect(posted[2].msg.ok.data).toBe(data);
    expect(posted[2].msg.ok.hist).toEqual(histogram(data));
    expect(posted[2].transfer).toEqual([data.buffer, posted[2].msg.ok.hist.counts.buffer]);

    fake.onmessage!({ data: { id: 3, op: "frame", buf: new ArrayBuffer(1) } });
    expect(posted[3].msg).toEqual({ id: 3, err: expect.stringMatching(/no header/) });
  });
});
