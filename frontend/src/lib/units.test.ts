// Expected strings computed by hand from the M2 client (src/stemview/static/app.js: kUnit, conv, fmt, detText).
import { describe, expect, test } from "vitest";
import type { UnitsModule } from "./contracts";
import type { Calib } from "./protocol";
import * as units from "./units";
import {
  availableUnits, conv, defaultUnit, detectorText, fmt, kDigits, kFactor, kfmt, resolveK,
} from "./units";

const calib = (o: Partial<Calib> = {}): Calib => ({
  centre: [100, 120], k_per_px: 0.44, k_unit: "mrad", ht_kv: 200, mrad_per_px: 0.44, inv_nm_per_px: 0.1754,
  scan_step: 0.5, scan_unit: "nm", ...o,
});
const A = calib();                                               // mrad + 1/nm
const B = calib({ mrad_per_px: 0, inv_nm_per_px: 0.2 });         // 1/nm only
const C = calib({ mrad_per_px: 0, inv_nm_per_px: 0, k_per_px: 0 });   // uncalibrated

test("module satisfies the UnitsModule contract", () => {
  const m: UnitsModule = units;
  expect(typeof m.conv).toBe("function");
});

describe("available and default units", () => {
  test("order mrad, 1/nm, px; only calibrated units", () => {
    expect(availableUnits(A)).toEqual(["mrad", "1/nm", "px"]);
    expect(availableUnits(B)).toEqual(["1/nm", "px"]);
    expect(availableUnits(C)).toEqual(["px"]);
  });
  test("pref if available, else mrad, else px", () => {
    expect(defaultUnit(A)).toBe("mrad");
    expect(defaultUnit(A, null)).toBe("mrad");
    expect(defaultUnit(A, "px")).toBe("px");
    expect(defaultUnit(A, "1/nm")).toBe("1/nm");
    expect(defaultUnit(A, "bogus")).toBe("mrad");
    expect(defaultUnit(B)).toBe("px");                          // 1/nm is not the default, as in M2
    expect(defaultUnit(B, "1/nm")).toBe("1/nm");
    expect(defaultUnit(B, "mrad")).toBe("px");
    expect(defaultUnit(C, "mrad")).toBe("px");
  });
  test("factors and digits", () => {
    expect(kFactor(A, "mrad")).toBe(0.44);
    expect(kFactor(A, "1/nm")).toBe(0.1754);
    expect(kFactor(A, "px")).toBe(1);
    expect(kFactor(C, "mrad")).toBe(0);
    expect([kDigits("px"), kDigits("mrad"), kDigits("1/nm")]).toEqual([1, 2, 2]);
    expect(resolveK(C, "mrad")).toEqual({ f: 1, u: "px", d: 1 });
    expect(resolveK(A, "1/nm")).toEqual({ f: 0.1754, u: "1/nm", d: 2 });
  });
});

describe("conv", () => {
  test("non-k units are printed as is", () => {
    expect(conv("%", 2, A, "mrad")).toEqual([1, "%", 2]);
    expect(conv("", 0, A, "mrad")).toEqual([1, "", 0]);
    expect(conv("px", 1, A, "mrad")).toEqual([1, "px", 1]);       // a literal "px" column is not converted
  });
  test("k follows the k unit, decimals from the factor", () => {
    expect(conv("k", 1, A, "mrad")).toEqual([0.44, "mrad", 2]);   // 1 - floor(log10 .44) = 2
    expect(conv("k", 1, A, "1/nm")).toEqual([0.1754, "1/nm", 2]);
    expect(conv("k", 1, A, "px")).toEqual([1, "px", 1]);
    expect(conv("k", 2, calib({ mrad_per_px: 12.5 }), "mrad")).toEqual([12.5, "mrad", 1]);
    expect(conv("k", 0, calib({ mrad_per_px: 25 }), "mrad")).toEqual([25, "mrad", 0]);   // never negative
    expect(conv("k", 1, C, "mrad")).toEqual([1, "px", 1]);       // uncalibrated -> px
  });
  test("a k column value as M2 prints it", () => {
    const [f, u, d] = conv("k", 1, A, "mrad");
    expect(`${(112.4 * f).toFixed(d)} ${u}`).toBe("49.46 mrad");
    const [g, w, e] = conv("k", 1, A, "1/nm");
    expect(`${(112.4 * g).toFixed(e)} ${w}`).toBe("19.71 1/nm");
  });
});

describe("fmt", () => {
  test.each([
    [0, "0"], [1234.5678, "1235"], [-2.5, "-2.5"], [0.1 + 0.2, "0.3"], [0.00123456, "0.001235"],
    [0.0005, "5.00e-4"], [-0.0005, "-5.00e-4"], [123456, "1.23e+5"], [99999.5, "100000"], [1e5, "1.00e+5"],
    [NaN, "NaN"], [Infinity, "Infinity"], [42, "42"], [3.14159, "3.142"],
  ])("fmt(%s) = %s", (v, s) => expect(fmt(v)).toBe(s));
  test("null is NaN", () => expect(fmt(null as unknown as number)).toBe("NaN"));
  test("kfmt", () => {
    expect(kfmt(0.444, 2)).toBe("+0.44");
    expect(kfmt(-1.3, 2)).toBe("-1.30");
    expect(kfmt(0, 1)).toBe("+0.0");
  });
});

describe("detectorText", () => {
  test("in mrad from the DP centre", () => {
    expect(detectorText({ kind: "ring", cy: 100, cx: 120, r0: 20, r1: 30 }, A, "mrad")).toBe("ring r 8.80–13.20 mrad");
    expect(detectorText({ kind: "ring", cy: 110, cx: 130, r0: 0, r1: 30 }, A, "mrad"))
      .toBe("ring r 0.00–13.20 mrad at k (4.40, 4.40)");
    expect(detectorText({ kind: "disk", cy: 90, cx: 120, r1: 10 }, A, "mrad")).toBe("disk r 4.40 mrad at k (0.00, -4.40)");
    expect(detectorText({ kind: "rect", y0: 90, y1: 110, x0: 100, x1: 140 }, A, "mrad"))
      .toBe("rect kx -9.02…8.58, ky -4.62…4.18 mrad");
    expect(detectorText({ kind: "spots", points: [[1, 2], [3, 4], [5, 6]], r: 7 }, A, "mrad")).toBe("3 disks, r 3.08 mrad");
  });
  test("in px", () => {
    expect(detectorText({ kind: "ring", r1: 30 }, A, "px")).toBe("ring r 0.0–30.0 px");
  });
});
