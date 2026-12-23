import { describe, expect, it } from "vitest";
import type { Display } from "./contracts";
import { NAN_RGB, lut, lutIndex } from "./gl/colormaps";
import { colorize, crc32, cropImage, npy, readText, safeName, withText } from "./export";
import { exportSubject } from "../exporting";
import type { Viewer } from "../state.svelte";

const enc = new TextEncoder();

function chunk(type: string, data: Uint8Array): Uint8Array {
  const c = new Uint8Array(12 + data.length), dv = new DataView(c.buffer);
  dv.setUint32(0, data.length); c.set(enc.encode(type), 4); c.set(data, 8);
  dv.setUint32(8 + data.length, crc32(c.subarray(4, 8 + data.length)));
  return c;
}
/** Signature + IHDR (1 x 1 RGBA) + IDAT stand-in + IEND: enough structure for the chunk code. */
function tinyPng(): Uint8Array {
  const ihdr = new Uint8Array(13); const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, 1); dv.setUint32(4, 1); ihdr.set([8, 6, 0, 0, 0], 8);
  const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", new Uint8Array([1, 2, 3])),
                 chunk("IEND", new Uint8Array())];
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
function chunks(png: Uint8Array) {
  const dv = new DataView(png.buffer, png.byteOffset), out: { type: string; crcOk: boolean }[] = [];
  for (let p = 8; p < png.length;) {
    const len = dv.getUint32(p), type = new TextDecoder().decode(png.subarray(p + 4, p + 8));
    out.push({ type, crcOk: dv.getUint32(p + 8 + len) === crc32(png.subarray(p + 4, p + 8 + len)) });
    p += 12 + len;
  }
  return out;
}

describe("PNG metadata", () => {
  it("crc32 check value", () => {
    expect(crc32(enc.encode("123456789"))).toBe(0xcbf43926);
  });
  it("iTXt goes right after IHDR with a valid CRC and reads back (UTF-8)", () => {
    const meta = JSON.stringify({ layer: "εxx", name: "scan · 5 poses", display: { vmin: -1.5 } });
    const png = withText(tinyPng(), "stemview", meta);
    expect(chunks(png).map((c) => c.type)).toEqual(["IHDR", "iTXt", "IDAT", "IEND"]);
    expect(chunks(png).every((c) => c.crcOk)).toBe(true);
    expect(JSON.parse(readText(png, "stemview")!)).toEqual(JSON.parse(meta));
    expect(readText(png, "other")).toBeNull();
    expect(() => withText(new Uint8Array(40), "k", "t")).toThrow("not a PNG");
  });
});

describe(".npy", () => {
  it("format 1.0 header, 64-byte aligned data, (height, width), cropped values", async () => {
    const w = 5, h = 3, data = Float32Array.from({ length: w * h }, (_, i) => i - 4.5);
    data[7] = NaN;
    const buf = new Uint8Array(await npy({ data, width: w, height: h }, { x0: 1, y0: 1, x1: 4, y1: 3 }).arrayBuffer());
    expect(Array.from(buf.subarray(0, 8))).toEqual([0x93, 78, 85, 77, 80, 89, 1, 0]);
    const hlen = new DataView(buf.buffer).getUint16(8, true);
    expect((10 + hlen) % 64).toBe(0);
    const header = new TextDecoder().decode(buf.subarray(10, 10 + hlen));
    expect(header).toMatch(/^\{'descr': '<f4', 'fortran_order': False, 'shape': \(2, 3\), \} *\n$/);
    const vals = new Float32Array(buf.slice(10 + hlen).buffer);
    expect(Array.from(vals)).toEqual([1.5, NaN, 3.5, 6.5, 7.5, 8.5]);         // rows 1-2, columns 1-3 of a 5-wide image
  });
  it("whole image when no crop; the export never shares the image buffer", async () => {
    const data = new Float32Array([1, 2, 3, 4]);
    const blob = npy({ data, width: 2, height: 2 });
    data[0] = 99;
    const buf = new Uint8Array(await blob.arrayBuffer()), hlen = new DataView(buf.buffer).getUint16(8, true);
    expect(Array.from(new Float32Array(buf.slice(10 + hlen).buffer))).toEqual([1, 2, 3, 4]);
  });
});

describe("colorize", () => {
  it("matches the shader's LUT index rule for every scale, NaN grey, alpha 255", () => {
    const vals = [NaN, -5, -0.01, 0, 0.3, 1, 2.5, 7, 9.99, 10, 11, 1e6, Infinity, -Infinity];
    for (const scale of ["linear", "log", "sqrt"] as const) {
      const d: Display = { cmap: "viridis", vmin: 0.5, vmax: 10, scale };
      const px = colorize({ data: Float32Array.from(vals), width: vals.length, height: 1 }, d), L = lut("viridis");
      vals.forEach((v, i) => {
        const q = lutIndex(v, d.vmin, d.vmax, scale);
        const want = q < 0 ? NAN_RGB : [L[3 * q], L[3 * q + 1], L[3 * q + 2]];
        expect([px[4 * i], px[4 * i + 1], px[4 * i + 2], px[4 * i + 3]], `${scale} ${v}`).toEqual([...want, 255]);
      });
    }
  });
});

describe("crop and names", () => {
  it("cropImage copies the rectangle row by row", () => {
    const img = { data: Float32Array.from({ length: 12 }, (_, i) => i), width: 4, height: 3 };
    expect(Array.from(cropImage(img, { x0: 1, y0: 1, x1: 3, y1: 3 }).data)).toEqual([5, 6, 9, 10]);
    expect(cropImage(img, null)).toBe(img);
  });
  it("safeName keeps letters, digits, . _ - and collapses the rest", () => {
    expect(safeName("scan1_εxx / ../x")).toBe("scan1_xx_.._x");
    expect(safeName("///")).toBe("stemview");
    expect(safeName("a b:c")).toBe("a_b_c");
  });

  const ds = { id: "scan1", name: "tilt series · 5 poses", grid: [0, 725, 23, 1023], n_poses: 5,
               calib: { centre: [255.5, 256.5], mrad_per_px: 0.44, inv_nm_per_px: 0.06, ht_kv: 20, scan_step: 0, scan_unit: "nm" } };
  const img = { data: new Float32Array(4), width: 2, height: 2 };
  const DP = { image: img, hist: null, hdr: { y0: 360, y1: 361, x0: 386, x1: 387, n: 5, total: 16638 } };
  const view = (over: Partial<Record<string, any>>) => ({
    m: { fft: false, show: "a", ref: null, view: "a", shown: "dp" in over ? over.dp : DP }, mode: "point",
    ds, mapImage: img, mapLayer: "exx", layerMeta: { name: "εxx" }, mapName: "εxx", mapUnit: "%",
    mapDisplay: { cmap: "RdBu_r", vmin: -1, vmax: 1, scale: "linear" },
    dp: DP,
    dpDisplay: { cmap: "inferno", vmin: 1, vmax: 50, scale: "log" }, dpSource: "all", inpaint: true, minPct: 50, maxPct: 99.8,
    ...over,
  }) as unknown as Viewer;

  it("map: dataset + layer (+ crop); virtual images are named 'virtual'", () => {
    expect(exportSubject(view({}), "map", null)!.name).toBe("scan1_exx");
    expect(exportSubject(view({}), "map", { x0: 10, y0: 20, x1: 110, y1: 70 })!.name).toBe("scan1_exx_crop_y20-69_x10-109");
    expect(exportSubject(view({ mapLayer: "__virtual", live: { name: "v", state: "preview" } }), "map", null)).toBeNull();
    expect(exportSubject(view({ mapLayer: "__virtual", live: { name: "v", state: "exact" } }), "map", null)!.name).toBe("scan1_virtual");
    const m = exportSubject(view({}), "map", null)!.meta;
    expect(m).toMatchObject({ kind: "map", layer: "exx", layer_name: "εxx", unit: "%", grid: ds.grid });
    expect(exportSubject(view({ mapImage: null }), "map", null)).toBeNull();
  });
  it("DP: pixel / ROI, pose, inpaint off, PACBED; metadata with pose-0 scan rectangle and calibration", () => {
    expect(exportSubject(view({}), "dp", null)!.name).toBe("scan1_dp_y360_x386");
    const roi = { y0: 100, y1: 140, x0: 300, x1: 360, n: 2400, total: 1 };
    expect(exportSubject(view({ dp: { image: img, hdr: roi, query: { rect: roi, poses: [2], inpaint: false } } }), "dp", null)!.name)
      .toBe("scan1_dp_y100-139_x300-359_pose2_noinpaint");
    expect(exportSubject(view({ dp: { image: img, hdr: null } }), "dp", null)!.name).toBe("scan1_pacbed");
    const m = exportSubject(view({}), "dp", null)!.meta;
    expect(m).toMatchObject({ kind: "dp", source: "aligned sum of 5 poses", frames: 5,
                              pose0_scan_rect: { y0: 360, y1: 361, x0: 409, x1: 410 },
                              calib: { mrad_per_px: 0.44, inv_nm_per_px: 0.06, ht_kv: 20 } });
  });
});
