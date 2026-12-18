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

  it("reads the M2 client's hashes", () => {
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
