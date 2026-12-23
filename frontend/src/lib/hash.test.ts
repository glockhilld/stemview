import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { datasetUrl, formatHash, parseHash, readHash, writeHash } from "./hash";
import type { ViewHash } from "./contracts";

beforeEach(() => { history.replaceState(null, "", "/app/?q=1"); });
afterEach(() => { vi.restoreAllMocks(); });

describe("parseHash / formatHash", () => {
  it("round-trips every key", () => {
    const v: ViewHash = { ds: "tilt series/2", layer: "exx", k: "1/nm", y: 12, x: 0, h: 3, w: 40 };
    const s = formatHash(v);
    expect(s).toBe("#ds=tilt+series%2F2&layer=exx&k=1%2Fnm&y=12&x=0&h=3&w=40");
    expect(parseHash(s)).toEqual(v);
  });

  it("omits undefined and empty values; empty state is an empty hash", () => {
    expect(formatHash({ ds: "a", layer: undefined, y: 1, x: 2 })).toBe("#ds=a&y=1&x=2");
    expect(formatHash({ layer: "" })).toBe("");
    expect(formatHash({})).toBe("");
  });

  it("reads a full hash", () => {
    expect(parseHash("#ds=scan1&layer=&k=mrad&y=5&x=7")).toEqual({ ds: "scan1", k: "mrad", y: 5, x: 7 });
    expect(parseHash("ds=scan1&layer=adf0&k=px&y=1&x=2&h=4&w=6")).toEqual({ ds: "scan1", layer: "adf0", k: "px", y: 1, x: 2, h: 4, w: 6 });
    expect(parseHash("#k=1/nm")).toEqual({ k: "1/nm" });
  });

  it("parses numbers strictly and ignores unknown keys and units", () => {
    expect(parseHash("#y=1e2&x=-1&h=1.5&w= 3")).toEqual({});
    expect(parseHash("#y=&x=abc&h=0&w=0")).toEqual({});
    expect(parseHash("#y=007&x=0&h=1&w=1")).toEqual({ y: 7, x: 0, h: 1, w: 1 });
    expect(parseHash("#y=99999999999999999999")).toEqual({});
    expect(parseHash("#k=nm&foo=bar&ds=a")).toEqual({ ds: "a" });
    expect(parseHash("")).toEqual({});
  });
});

describe("the whole view", () => {
  it("round-trips detector, CoM map, displays and source; nonsense is ignored", () => {
    const v: ViewHash = {
      ds: "d", src: "p1", det: { kind: "ring", cy: 1.5, cx: 2, r0: 3, r1: 4, a0: -45, a1: 45 }, com: { maps: ["icom"], descan: true, highpass: 20, pose: 0 },
      map: ["viridis", -0.01, 0.02], dp: ["log", "magma", 0, 1234, true],
    };
    expect(parseHash(formatHash(v))).toEqual(v);
    expect(formatHash({ map: ["gray", 1 / 3, 1e-9] })).toContain("0.333333");
    expect(parseHash("#src=/etc&det={&com=[]&map=[1,2,3]&dp=[\"log\",\"x\",null,1]")).toEqual({});
    expect(parseHash('#det={"kind":"what"}&com={"maps":["q"]}&map=null&dp=3')).toEqual({});
    for (const d of ['{"kind":"combine"}', '{"kind":"combine","parts":[]}', '{"kind":"ring"}', '{"kind":"spots","r":2,"points":3}', "null",
      '{"kind":"combine","parts":[{"weight":1,"det":{"kind":"combine","parts":[]}}]}']) expect(parseHash("#det=" + encodeURIComponent(d))).toEqual({});
  });
});

describe("readHash / writeHash", () => {
  it("writes with replaceState (no navigation, no history entry, no hashchange) and reads back", () => {
    const spy = vi.spyOn(history, "replaceState");
    const changed = vi.fn();
    window.addEventListener("hashchange", changed);
    const len = history.length;
    writeHash({ ds: "d", layer: "l", k: "mrad", y: 1, x: 2 });
    expect(spy).toHaveBeenCalledTimes(1);
    expect(location.hash).toBe("#ds=d&layer=l&k=mrad&y=1&x=2");
    expect(location.pathname + location.search).toBe("/app/?q=1");
    expect(history.length).toBe(len);
    expect(readHash()).toEqual({ ds: "d", layer: "l", k: "mrad", y: 1, x: 2 });
    writeHash({ ds: "d", layer: "l", k: "mrad", y: 1, x: 2 });              // unchanged: no call
    expect(spy).toHaveBeenCalledTimes(1);
    window.removeEventListener("hashchange", changed);
    expect(changed).not.toHaveBeenCalled();
  });

  it("an empty state removes the hash", () => {
    writeHash({ ds: "d" });
    writeHash({});
    expect(location.hash).toBe("");
    expect(location.href.endsWith("/app/?q=1")).toBe(true);
  });
});


describe("datasetUrl", () => {
  it("same origin and path, only ds (and k), encoded", () => {
    const loc = { origin: "http://127.0.0.1:50123", pathname: "/" };
    expect(datasetUrl(loc, "scan1", "1/nm")).toBe("http://127.0.0.1:50123/#ds=scan1&k=1%2Fnm");
    expect(datasetUrl(loc, "a b&c")).toBe("http://127.0.0.1:50123/#ds=a+b%26c");
    expect(parseHash(new URL(datasetUrl(loc, "a b&c", "mrad")).hash)).toEqual({ ds: "a b&c", k: "mrad" });
  });
});
