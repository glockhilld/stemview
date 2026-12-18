import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createPerf, METRICS, NOTIFY_MS, WINDOW, perf, record, stats, subscribe } from "./perf";

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

function npQuantile(v: number[], q: number) {
  const s = [...v].sort((a, b) => a - b), r = q * (s.length - 1), k = Math.floor(r);
  return k + 1 < s.length ? s[k] + (r - k) * (s[k + 1] - s[k]) : s[k];
}

describe("perf", () => {
  it("reports every metric, empty ones as NaN with n = 0", () => {
    const p = createPerf(), s = p.stats();
    expect(Object.keys(s).sort()).toEqual([...METRICS].sort());
    expect(s["frame"].n).toBe(0);
    expect(s["frame"].p50).toBeNaN();
    expect(s["frame"].last).toBeNaN();
    expect(p.enabled).toBe(false);
  });

  it("p50 / p95 / last over a rolling window of the last 200 samples", () => {
    const p = createPerf(), all: number[] = [];
    for (let i = 0; i < 350; i++) {
      const v = ((i * 37) % 101) + (i > 300 ? 50 : 0);
      all.push(v);
      p.record("dp.client", v);
    }
    const win = all.slice(-WINDOW), s = p.stats()["dp.client"];
    expect(s.n).toBe(WINDOW);
    expect(s.last).toBe(all[all.length - 1]);
    expect(s.p50).toBeCloseTo(npQuantile(win, 0.5), 10);
    expect(s.p95).toBeCloseTo(npQuantile(win, 0.95), 10);
    p.record("frame", 16.7);
    expect(p.stats()["frame"]).toEqual({ last: 16.7, p50: 16.7, p95: 16.7, n: 1 });
  });

  it("ignores NaN samples", () => {
    const p = createPerf();
    p.record("frame", NaN);
    expect(p.stats()["frame"].n).toBe(0);
  });

  it("notifies subscribers at most 4 times a second", () => {
    const p = createPerf(), at: number[] = [], fn = vi.fn(() => at.push(Date.now()));
    const off = p.subscribe(fn);
    for (let i = 0; i < 100; i++) p.record("frame", i);
    expect(fn).not.toHaveBeenCalled();
    vi.advanceTimersByTime(NOTIFY_MS);
    expect(fn).toHaveBeenCalledTimes(1);
    for (let t = 0; t < 2000; t += 10) { p.record("frame", 1); vi.advanceTimersByTime(10); }   // 100 Hz
    expect(at.length).toBeGreaterThanOrEqual(1 + 7);
    for (let i = 1; i < at.length; i++) expect(at[i] - at[i - 1]).toBeGreaterThanOrEqual(NOTIFY_MS);
    off();
    p.record("frame", 1);
    vi.advanceTimersByTime(10 * NOTIFY_MS);
    const n = fn.mock.calls.length;
    p.record("frame", 1);
    vi.advanceTimersByTime(10 * NOTIFY_MS);
    expect(fn.mock.calls.length).toBe(n);
  });

  it("schedules nothing while nobody listens", () => {
    const p = createPerf();
    for (let i = 0; i < 1000; i++) p.record("dp.server", i);
    expect(vi.getTimerCount()).toBe(0);
    const off = p.subscribe(() => {});
    p.record("dp.server", 1);
    expect(vi.getTimerCount()).toBe(1);
    off();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("a failing subscriber does not stop the others", () => {
    const p = createPerf(), ok = vi.fn();
    vi.spyOn(console, "error").mockImplementation(() => {});
    p.subscribe(() => { throw new Error("x"); });
    p.subscribe(ok);
    p.record("frame", 1);
    vi.advanceTimersByTime(NOTIFY_MS);
    expect(ok).toHaveBeenCalledTimes(1);
  });

  it("the module functions use the shared instance", () => {
    record("layer.switch", 12.5);
    expect(stats()["layer.switch"].last).toBe(12.5);
    expect(perf.stats()["layer.switch"].last).toBe(12.5);
    const fn = vi.fn(), off = subscribe(fn);
    record("layer.switch", 1);
    vi.advanceTimersByTime(NOTIFY_MS);
    expect(fn).toHaveBeenCalled();
    off();
    perf.enabled = true;
    expect(perf.enabled).toBe(true);
  });
});
