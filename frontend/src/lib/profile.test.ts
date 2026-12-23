import { describe, expect, it } from "vitest";
import { spectrum } from "./fft";
import { histogram } from "./histogram";
import { histogramCurve, lineAngle, lineLength, lineProfile, niceLength, packBits, radialProfile, within } from "./profile";

const image = (h: number, w: number, f: (y: number, x: number) => number) => {
  const data = new Float32Array(h * w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = f(y, x);
  return { data, width: w, height: h };
};

describe("profiles", () => {
  it("radial: the mean per distance, without masked pixels and NaN", () => {
    const img = image(21, 31, (y, x) => Math.round(Math.hypot(y - 10, x - 12)));
    const mask = new Uint8Array(21 * 31);
    img.data[10 * 31 + 13] = 500; mask[10 * 31 + 13] = 1;
    img.data[11 * 31 + 12] = NaN;
    const p = radialProfile(img, [10, 12], mask);
    expect([...p.y.slice(0, 19)]).toEqual([...p.x.slice(0, 19)]);
    expect(p.x.at(-1)).toBeGreaterThanOrEqual(20);
  });

  it("line: one value per px, linear in between, averaged across", () => {
    const img = image(20, 30, (y, x) => 2 * x + 3 * y);
    const l = { y0: 5.5, x0: 2.5, y1: 5.5, x1: 12.5 };                       // from pixel (5, 2) to (5, 12)
    expect([...lineProfile(img, l).y]).toEqual(Array.from({ length: 11 }, (_, i) => 2 * (2 + i) + 15));
    const slanted = lineProfile(img, { y0: 4, x0: 4, y1: 10, x1: 12 }, 5);      // a plane stays linear, whatever the width
    expect(slanted.x.at(-1)).toBeCloseTo(10);
    for (let i = 0; i < slanted.x.length; i++) expect(slanted.y[i]).toBeCloseTo(2 * (3.5 + 0.8 * slanted.x[i]) + 3 * (3.5 + 0.6 * slanted.x[i]), 4);
    const out = lineProfile(img, { y0: 5.5, x0: 25.5, y1: 5.5, x1: 35.5 });
    expect([out.y[4], out.y[6]]).toEqual([2 * 29 + 15, NaN]);
    expect([lineLength(l), lineAngle(l), lineAngle({ y0: 0, x0: 0, y1: 1, x1: 0 })]).toEqual([10, 0, 90]);
    expect(lineProfile(img, { y0: 1, x0: 1, y1: 1, x1: 1 }).y).toHaveLength(2);
  });

  it("histogram curve, nice lengths", () => {
    const h = histogram(Float32Array.from({ length: 1000 }, (_, i) => i - 500), 10), c = histogramCurve(h);
    expect([...c.y].reduce((a, b) => a + b)).toBe(1000);
    expect([c.x[0], c.x[9]]).toEqual([-500, 499]);             // the ends are those of the values
    const few = histogramCurve(h, 4);
    expect([few.y.length, [...few.y].reduce((a, b) => a + b)]).toEqual([4, 1000]);
    expect([0.03, 1, 1.2, 4.9, 7, 1e4].map(niceLength).map((v) => +v.toPrecision(3))).toEqual([0.05, 1, 2, 5, 10, 1e4]);
  });

  it("positions in a range and their bits as numpy.packbits makes them", () => {
    const img = image(5, 7, (y, x) => (y === 2 && x === 3 ? NaN : y * 7 + x));
    const r = within(img, 9, 23);
    expect([r.n, r.rect]).toEqual([14, { y0: 1, y1: 4, x0: 0, x1: 7 }]);
    // rows 1..3: 0011111 1110111 1110000 -> 00111111 11011111 10000000(padded)
    expect([...atob(packBits(r.on, 7, r.rect!))].map((c) => c.charCodeAt(0))).toEqual([0b00111111, 0b11011111, 0b10000000]);
    expect(within(img, 100, 200).rect).toBeNull();
    expect(within({ data: Float32Array.from([0.3, 0.1]), width: 2, height: 1 }, 0.1, 0.3).n).toBe(2);      // limits as float32
  });
});

describe("spectrum", () => {
  it.each([[16, 32], [15, 22], [1, 8], [7, 1]])("%i x %i equals the plain sum", (h, w) => {
    const img = image(h, w, (y, x) => Math.sin(y * 1.3) + Math.cos(x * 0.7 + y) + ((x * 7 + y * 3) % 5));
    if (h > 5) img.data[5] = NaN;
    const S = spectrum(img), n = S.width, good = [...img.data].filter(Number.isFinite), mean = good.reduce((a, b) => a + b) / good.length;
    expect([n, S.height]).toEqual([w > 8 ? 32 : 8, n]);
    for (const [ky, kx] of [[0, 0], [1, 2], [n - 1, n >> 1], [n >> 1, n - 1]]) {
      let re = 0, im = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const v = img.data[y * w + x];
        if (!Number.isFinite(v)) continue;
        const t = (v - mean) * Math.sin((Math.PI * (y + 0.5)) / h) ** 2 * Math.sin((Math.PI * (x + 0.5)) / w) ** 2;
        const a = (-2 * Math.PI * ((ky - n / 2) * y + (kx - n / 2) * x)) / n;
        re += t * Math.cos(a); im += t * Math.sin(a);
      }
      expect(S.data[ky * n + kx]).toBeCloseTo(Math.hypot(re, im), 4);
    }
  });
});
