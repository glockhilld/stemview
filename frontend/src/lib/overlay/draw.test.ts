import { describe, expect, test } from "vitest";
import type { DrawModule, ViewInfo } from "../contracts";
import type { Prim } from "../protocol";
import * as drawModule from "./draw";
import {
  OVERLAY_STYLE, drawCentre, drawDetector, drawKAxes, drawLine, drawScaleBar, drawPrims, drawSelection, kAxisTicks, keyAt, maskRGBA,
  sameKey, visiblePrims, withDetectorDefaults,
} from "./draw";

// ViewInfo of a view at `scale` device px per image px (devicePixelRatio 1).
const view = (scale: number): ViewInfo => ({ scale, px: (n) => n / scale, width: 200, height: 200, visible: { x0: 0, y0: 0, x1: 200, y1: 200 } });

type Call = [string, ...unknown[]];
/** A CanvasRenderingContext2D stand-in that records method calls and property writes. */
function mockCtx() {
  const calls: Call[] = [];
  const state: Record<string, unknown> = {};
  const ctx = new Proxy({} as Record<string, unknown>, {
    get(_, k: string) {
      if (k in state) return state[k];
      return (...a: unknown[]) => { calls.push([k, ...a]); };
    },
    set(_, k: string, v) { state[k] = v; calls.push([`=${k}`, v]); return true; },
  });
  return { ctx: ctx as unknown as CanvasRenderingContext2D, calls };
}
const named = (calls: Call[], name: string) => calls.filter((c) => c[0] === name);

const base = { group: "g", style: "primary" as const };
const all = () => true;

test("module satisfies the DrawModule contract", () => {
  const m: DrawModule = drawModule;
  expect(Object.keys(m.OVERLAY_STYLE)).toEqual(["fg", "primary", "secondary", "muted", "accent", "warn"]);
});

describe("keyAt", () => {
  const prims: Prim[] = [
    { ...base, kind: "circle", key: 1, cy: 50, cx: 50, r: 5, dash: false },
    { ...base, kind: "marker", key: "a", cy: 50, cx: 60, shape: "plus" },
    { ...base, kind: "circle", cy: 70, cx: 70, r: 10, dash: false },                 // no key
    { ...base, kind: "marker", key: 2, cy: 80, cx: 80, shape: "dot", group: "hidden" },
    { ...base, kind: "label", key: 3, cy: 10, cx: 10, text: "x" },
    { ...base, kind: "vector", key: 7, cy: 10, cx: 30, dy: 1, dx: 1 },
    { ...base, kind: "circle", key: 4, cy: 30, cx: 80, r: null, dash: false },        // no radius
    { ...base, kind: "circle", key: 5, cy: 20, cx: 20, r: 5, dash: false },
    { ...base, kind: "circle", key: 6, cy: 20, cx: 24, r: 5, dash: false },
  ];
  const notHidden = (g: string) => g !== "hidden";
  // pointer in image coordinates: primitive (cy, cx) sits at (cy + .5, cx + .5)
  const at = (cy: number, cx: number) => ({ y: cy + 0.5, x: cx + 0.5 });

  test("circle within r + 3 px (inclusive)", () => {
    expect(keyAt(prims, at(50, 57.9), view(4), all)).toBe(1);
    expect(keyAt(prims, at(50, 42), view(4), all)).toBe(1);             // exactly r + 3
    expect(keyAt(prims, at(50, 41.9), view(4), all)).toBeNull();
  });
  test("marker within 6 CSS px, so it depends on the zoom", () => {
    expect(keyAt(prims, at(50, 61.4), view(4), all)).toBe("a");          // 1.4 image px <= 6 / 4
    expect(keyAt(prims, at(50, 61.6), view(4), all)).toBeNull();
    expect(keyAt(prims, at(55, 60), view(1), all)).toBe("a");            // 5 px <= 6 CSS px at scale 1
  });
  test("nearest wins", () => {
    expect(keyAt(prims, at(20, 23), view(4), all)).toBe(6);
    expect(keyAt(prims, at(20, 21.9), view(4), all)).toBe(5);
    expect(keyAt(prims, at(50, 58), view(0.5), all)).toBe("a");          // inside circle 1 too, marker nearer
  });
  test("only visible groups, keyed circles / markers with coordinates", () => {
    expect(keyAt(prims, at(80, 80), view(4), all)).toBe(2);
    expect(keyAt(prims, at(80, 80), view(4), notHidden)).toBeNull();
    expect(keyAt(prims, at(70, 70), view(4), all)).toBeNull();          // unkeyed
    expect(keyAt(prims, at(10, 10), view(4), all)).toBeNull();          // labels are not hit
    expect(keyAt(prims, at(10, 30), view(4), all)).toBeNull();          // nor vectors
    expect(keyAt(prims, at(30, 80), view(4), all)).toBeNull();          // r null
    expect(keyAt([], at(0, 0), view(4), all)).toBeNull();
  });
});

test("visiblePrims and sameKey", () => {
  const prims: Prim[] = [
    { ...base, kind: "marker", cy: null, cx: 1, shape: "dot" },
    { ...base, kind: "vector", cy: 1, cx: 1, dy: null, dx: 1 },
    { ...base, kind: "label", cy: 1, cx: 1, text: "ok" },
    { ...base, kind: "label", cy: 1, cx: 1, text: "off", group: "off" },
  ];
  expect(visiblePrims(prims, (g) => g !== "off").map((p) => p.kind)).toEqual(["label"]);
  expect(sameKey(3, "3")).toBe(true);
  expect(sameKey(null, null)).toBe(false);
  expect(sameKey(0, null)).toBe(false);
});

describe("k axes", () => {
  test.each([
    // [45 CSS px in image px, factor, step in the k unit, decimals]
    [15, 0.44, 10, 0], [15, 1, 20, 0], [1.125, 0.44, 0.5, 1], [45, 0.1754, 10, 0], [0.1, 0.44, 0.05, 2],
    [2, 1, 2, 0], [90, 0.44, 50, 0], [5, 0.1754, 1, 0], [0.5, 1, 0.5, 1],
  ])("px45 %s, factor %s -> step %s, %s decimals", (px45, f, kstep, dec) => {
    const t = kAxisTicks(px45, f);
    expect(t.kstep).toBeCloseTo(kstep, 12);
    expect(t.dec).toBe(dec);
    expect(t.step).toBeCloseTo(kstep / f, 9);
  });
  test("tick labels on both axes, titles with the unit", () => {
    const { ctx, calls } = mockCtx();
    drawKAxes(ctx, view(3), { centre: [49.5, 49.5], sig: [100, 100], factor: 1, unit: "px" });
    const labels = named(calls, "fillText").map((c) => c[1]);
    expect(labels).toEqual(["-40", "-20", "20", "40", "-40", "-20", "20", "40", "kx [px]", "ky [px]"]);
  });
  test("mrad labels", () => {
    const { ctx, calls } = mockCtx();
    drawKAxes(ctx, view(3), { centre: [49.5, 49.5], sig: [100, 100], factor: 0.44, unit: "mrad" });
    const labels = named(calls, "fillText").map((c) => c[1]);
    expect(labels.slice(0, 4)).toEqual(["-20", "-10", "10", "20"]);
    expect(labels.at(-1)).toBe("ky [mrad]");
  });
});

describe("drawing", () => {
  test("prims: style colours, hovered key on top in white at double width", () => {
    const { ctx, calls } = mockCtx();
    const prims: Prim[] = [
      { ...base, kind: "circle", key: 1, cy: 10, cx: 10, r: 4, dash: true },
      { ...base, style: "warn", kind: "circle", key: 2, cy: 20, cx: 20, r: 4, dash: false },
      { ...base, style: "accent", kind: "vector", cy: 5, cx: 5, dy: 1, dx: 0 },
    ];
    drawPrims(ctx, view(2), prims, { visible: all, vectorScale: 10, hoverKey: "1" });
    const strokes = named(calls, "=strokeStyle").map((c) => c[1]);
    expect(strokes).toEqual([OVERLAY_STYLE.warn, OVERLAY_STYLE.accent, "#ffffff"]);
    const widths = named(calls, "=lineWidth").map((c) => c[1]);
    expect(widths).toEqual([0.7, 0.7, 1.4]);                          // px(1.4) at scale 2; doubled when hovered
    expect(named(calls, "setLineDash")).toEqual([["setLineDash", []], ["setLineDash", []],
      ["setLineDash", [1.5, 1.5]], ["setLineDash", []]]);
    const arcs = named(calls, "arc");
    expect(arcs.at(-1)).toEqual(["arc", 10.5, 10.5, 4, 0, 2 * Math.PI]);   // + 0.5 pixel centre
  });
  test("vector scale 0 hides vectors; labels in bold when hovered", () => {
    const { ctx, calls } = mockCtx();
    drawPrims(ctx, view(1), [
      { ...base, kind: "vector", cy: 5, cx: 5, dy: 1, dx: 0 },
      { ...base, kind: "label", key: 9, cy: 5, cx: 5, text: "<s>" },
    ], { visible: all, vectorScale: 0, hoverKey: 9 });
    expect(named(calls, "lineTo")).toEqual([]);
    expect(named(calls, "=font")).toEqual([["=font", "bold 11px sans-serif"]]);
    expect(named(calls, "fillText")).toEqual([["fillText", "<s>", 5.5, 5.5]]);
  });
  test("centre cross", () => {
    const { ctx, calls } = mockCtx();
    drawCentre(ctx, view(1), [10, 20]);
    expect(named(calls, "moveTo")).toEqual([["moveTo", 14.5, 10.5], ["moveTo", 20.5, 4.5]]);
  });
  test("ring detector: even-odd path with the defaults filled in", () => {
    const { ctx, calls } = mockCtx();
    drawDetector(ctx, view(1), { kind: "ring", r0: 5, r1: 9 }, { centre: [10, 20] });
    expect(named(calls, "arc")).toEqual([["arc", 20.5, 10.5, 9, 0, 2 * Math.PI],
      ["arc", 20.5, 10.5, 5, 0, 2 * Math.PI, true]]);
    expect(named(calls, "fill")).toEqual([["fill", "evenodd"]]);
    expect(withDetectorDefaults({ kind: "ring", r1: 3 }, [1, 2])).toEqual({ kind: "ring", r1: 3, cy: 1, cx: 2, r0: 0 });
  });
  test("selection: pixel cross (+ square when zoomed in), ROI rectangle", () => {
    let m = mockCtx();
    drawSelection(m.ctx, view(2), { y0: 3, y1: 4, x0: 5, x1: 6 }, { locked: false, roi: false });
    expect(named(m.calls, "rect")).toEqual([]);
    expect(named(m.calls, "=strokeStyle").map((c) => c[1])).toEqual(["rgba(0,0,0,.75)", "#4fe3ff"]);
    m = mockCtx();
    drawSelection(m.ctx, view(8), { y0: 3, y1: 4, x0: 5, x1: 6 }, { locked: true, roi: false });
    expect(named(m.calls, "rect")).toEqual([["rect", 5, 3, 1, 1], ["rect", 5, 3, 1, 1]]);
    expect(named(m.calls, "=strokeStyle").at(-1)?.[1]).toBe("#ffd23f");
    m = mockCtx();
    drawSelection(m.ctx, view(1), { y0: 3, y1: 9, x0: 5, x1: 7 }, { locked: true, roi: true });
    expect(named(m.calls, "rect")).toEqual([["rect", 5, 3, 2, 6], ["rect", 5, 3, 2, 6]]);
  });
  test("mask colours", () => {
    expect(Array.from(maskRGBA(new Uint8Array([0, 1, 2]), 3))).toEqual(
      [0, 0, 0, 0, 255, 60, 60, 150, 60, 140, 255, 70]);
  });
});

describe("measuring", () => {
  test("a segment of a ring; parts of a combination in two colours", () => {
    const { ctx, calls } = mockCtx();
    const ring = { kind: "ring" as const, cy: 10, cx: 20, r0: 5, r1: 9 };
    drawDetector(ctx, view(1), { ...ring, a0: -45, a1: 45 });
    expect(named(calls, "arc").map((c) => c.slice(1, 6))).toEqual([[20.5, 10.5, 9, -Math.PI / 4, Math.PI / 4], [20.5, 10.5, 5, Math.PI / 4, -Math.PI / 4]]);
    calls.length = 0;
    drawDetector(ctx, view(1), { kind: "combine", parts: [{ det: ring, weight: 1 }, { det: { ...ring, r1: 7 }, weight: -1 }] });
    expect(new Set(named(calls, "=strokeStyle").map((c) => c[1])).size).toBe(2);
    expect(named(calls, "stroke")).toHaveLength(2);
  });

  test("scale bar: a round length in the visible corner, none without a scale", () => {
    const { ctx, calls } = mockCtx();
    const v = { ...view(2), visible: { x0: 50, y0: 20, x1: 110, y1: 80 } };
    drawScaleBar(ctx, v, 0.5, "nm");                                       // 60 px = 30 nm wide: 5 nm = 10 px
    expect(named(calls, "fillRect")).toEqual([["fillRect", 55, 73, 10, 2]]);
    expect(named(calls, "fillText")[0][1]).toBe("5 nm");
    calls.length = 0;
    drawScaleBar(ctx, v, 0, "nm");
    expect(calls).toEqual([]);
  });

  test("line with its width", () => {
    const { ctx, calls } = mockCtx();
    drawLine(ctx, view(1), { y0: 0, x0: 0, y1: 0, x1: 10 }, 4);
    expect(named(calls, "lineTo").at(-1)).toEqual(["lineTo", 10, 2]);
  });
});
