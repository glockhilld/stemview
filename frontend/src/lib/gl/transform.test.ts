import { describe, expect, it } from "vitest";
import {
  DRAG_THRESHOLD, MAX_SCALE, MIN_SCALE, deviceMatrix, fitTransform, isInside, keepCentre, panBy, pointerPos,
  toImage, toScreen, viewInfo, wheelFactor, zoomAt,
} from "./transform";

describe("fit", () => {
  it("fits the limiting dimension and centres the other", () => {
    expect(fitTransform(800, 600, 100, 100)).toEqual({ scale: 6, ox: 100, oy: 0 });
    expect(fitTransform(400, 600, 200, 100)).toEqual({ scale: 2, ox: 0, oy: 200 });
  });

  it("maps the image corners onto the view (centred)", () => {
    const t = fitTransform(733, 411, 1000, 512);
    const a = toScreen(t, 0, 0), b = toScreen(t, 1000, 512);
    expect(Math.min(a.x, a.y)).toBeCloseTo(0, 9);
    expect(a.x + b.x).toBeCloseTo(733, 9);
    expect(a.y + b.y).toBeCloseTo(411, 9);
    expect(b.x - a.x <= 733 + 1e-9 && b.y - a.y <= 411 + 1e-9).toBe(true);
  });

  it("degenerate sizes give the identity", () => {
    expect(fitTransform(0, 100, 10, 10)).toEqual({ scale: 1, ox: 0, oy: 0 });
    expect(fitTransform(100, 100, 0, 10)).toEqual({ scale: 1, ox: 0, oy: 0 });
  });
});

describe("zoom and pan", () => {
  it("zoom at the cursor keeps the image point under it fixed", () => {
    let t = fitTransform(640, 480, 512, 512);
    for (const [sx, sy, f] of [[100, 50, 1.7], [639, 0, 0.3], [321.25, 240.5, 12], [0, 0, 1.0001]]) {
      const before = toImage(t, sx, sy);
      t = zoomAt(t, sx, sy, f);
      const after = toImage(t, sx, sy);
      expect(after.x).toBeCloseTo(before.x, 9);
      expect(after.y).toBeCloseTo(before.y, 9);
    }
  });

  it("clamps the scale and still keeps the point fixed", () => {
    const t0 = { scale: 1, ox: 10, oy: 20 };
    const big = zoomAt(t0, 50, 60, 1e9), small = zoomAt(t0, 50, 60, 1e-9);
    expect(big.scale).toBe(MAX_SCALE);
    expect(small.scale).toBe(MIN_SCALE);
    for (const t of [big, small]) {
      const p = toImage(t, 50, 60);
      expect(p.x).toBeCloseTo(40, 6);
      expect(p.y).toBeCloseTo(40, 6);
    }
  });

  it("wheel factor is the M2 one and normalises line / page deltas", () => {
    expect(wheelFactor(100)).toBeCloseTo(Math.exp(-0.15), 15);
    expect(wheelFactor(-100)).toBeCloseTo(1 / wheelFactor(100), 12);
    expect(wheelFactor(3, 1)).toBeCloseTo(Math.exp(-48 * 0.0015), 15);
    expect(wheelFactor(1, 2, 500)).toBeCloseTo(Math.exp(-500 * 0.0015), 15);
  });

  it("pan moves the image with the pointer", () => {
    const t = panBy({ scale: 3, ox: 5, oy: 7 }, 10, -4);
    expect(t).toEqual({ scale: 3, ox: 15, oy: 3 });
  });

  it("resize keeps the image point at the view centre", () => {
    const t = { scale: 2.5, ox: -40, oy: 13 };
    const c0 = toImage(t, 400 / 2, 300 / 2);
    const t1 = keepCentre(t, 400, 300, 523, 211);
    const c1 = toImage(t1, 523 / 2, 211 / 2);
    expect(c1.x).toBeCloseTo(c0.x, 12);
    expect(c1.y).toBeCloseTo(c0.y, 12);
  });
});

describe("coordinates", () => {
  it("screen <-> image round trips", () => {
    const t = { scale: 3.7, ox: -123.4, oy: 56.7 };
    for (const [x, y] of [[0, 0], [10.5, 3.25], [999.99, 0.01], [-5, 2000]]) {
      const s = toScreen(t, x, y), p = toImage(t, s.x, s.y);
      expect(p.x).toBeCloseTo(x, 9);
      expect(p.y).toBeCloseTo(y, 9);
    }
  });

  it("pixel (i, j) covers [j, j+1] x [i, i+1]; inside is half-open", () => {
    const t = { scale: 10, ox: 0, oy: 0 };
    const p = pointerPos(t, 35, 72, 8, 8);           // screen (35, 72) -> image (3.5, 7.2): row 7, column 3
    expect(p).toEqual({ x: 3.5, y: 7.2, inside: true });
    expect(Math.floor(p.y)).toBe(7);
    expect(Math.floor(p.x)).toBe(3);
    const c = toScreen(t, 3 + 0.5, 7 + 0.5);          // centre of pixel (7, 3)
    expect(c).toEqual({ x: 35, y: 75 });
    expect(pointerPos(t, 80, 10, 8, 8).inside).toBe(false);   // x = 8 is outside an 8-wide image
    expect(pointerPos(t, -0.01, 10, 8, 8).inside).toBe(false);
    expect(isInside(0, 0, 8, 8)).toBe(true);
    expect(isInside(7.999, 7.999, 8, 8)).toBe(true);
  });

  it("px(n) converts CSS pixels to image units", () => {
    const v = viewInfo({ scale: 4, ox: 1, oy: 2 }, 512, 256);
    expect(v.px(8)).toBe(2);
    expect(v.scale).toBe(4);
    expect([v.width, v.height]).toEqual([512, 256]);
    const t = { scale: 0.25, ox: 0, oy: 0 };
    expect(viewInfo(t, 1, 1).px(1) * t.scale).toBe(1);   // n CSS px back on screen
  });

  it("device matrix maps image units to device pixels", () => {
    const t = { scale: 3, ox: 10, oy: 20 }, [a, b, c, d, e, f] = deviceMatrix(t, 2, 2);
    const x = 4, y = 5;
    expect([a * x + c * y + e, b * x + d * y + f]).toEqual([2 * (3 * 4 + 10), 2 * (3 * 5 + 20)]);
  });

  it("drag threshold is the M2 one", () => expect(DRAG_THRESHOLD).toBe(3));
});
