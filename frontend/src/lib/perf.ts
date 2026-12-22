// Performance metrics for the debug panel: a rolling window of the last 200 samples per metric, p50 / p95 on
// demand, subscribers notified at most 4 times a second. Recording is a ring-buffer write, so it stays on
// whether or not the panel is open; nothing is scheduled while nobody listens.

import type { Metric, MetricStats, PerfModule } from "./contracts";

export const METRICS: readonly Metric[] = ["dp.client", "dp.server", "dp.network", "display.update", "virtual.live",
  "layer.switch", "frame"];
export const WINDOW = 200;
export const NOTIFY_MS = 250;

class Ring {
  buf = new Float64Array(WINDOW);
  n = 0;                 // samples held (<= WINDOW)
  i = 0;                 // next write position
  last = NaN;
  push(v: number) {
    this.buf[this.i] = v;
    this.i = (this.i + 1) % WINDOW;
    if (this.n < WINDOW) this.n++;
    this.last = v;
  }
}

/** Linear interpolation between order statistics (numpy's default) of sorted values. */
function quantile(sorted: Float64Array, q: number): number {
  const n = sorted.length;
  if (!n) return NaN;
  const r = q * (n - 1), k = Math.floor(r), f = r - k;
  return k + 1 < n ? sorted[k] + f * (sorted[k + 1] - sorted[k]) : sorted[k];
}

export function createPerf(): PerfModule {
  const rings = new Map<Metric, Ring>(METRICS.map((m) => [m, new Ring()]));
  const subs = new Set<() => void>();
  let timer: ReturnType<typeof setTimeout> | null = null;
  let lastNotify = -Infinity;

  const notify = () => {
    timer = null;
    lastNotify = performance.now();
    for (const fn of [...subs]) {
      try { fn(); } catch (e) { console.error("perf subscriber failed:", e); }
    }
  };

  return {
    enabled: false,
    record(m: Metric, ms: number): void {
      if (!(ms === ms)) return;                                  // NaN
      let r = rings.get(m);
      if (!r) rings.set(m, (r = new Ring()));
      r.push(ms);
      if (subs.size && timer === null) {
        timer = setTimeout(notify, Math.max(0, NOTIFY_MS - (performance.now() - lastNotify)));
      }
    },
    stats(): Record<Metric, MetricStats> {
      const out = {} as Record<Metric, MetricStats>;
      for (const [m, r] of rings) {
        const s = r.buf.slice(0, r.n).sort();
        out[m] = { last: r.last, p50: quantile(s, 0.5), p95: quantile(s, 0.95), n: r.n };
      }
      return out;
    },
    subscribe(fn: () => void): () => void {
      subs.add(fn);
      return () => {
        subs.delete(fn);
        if (!subs.size && timer !== null) { clearTimeout(timer); timer = null; }
      };
    },
  };
}

/** The page's metrics (the debug panel reads these; `perf.enabled` = panel open). */
export const perf: PerfModule = createPerf();

export const record = (m: Metric, ms: number): void => perf.record(m, ms);
export const stats = (): Record<Metric, MetricStats> => perf.stats();
export const subscribe = (fn: () => void): (() => void) => perf.subscribe(fn);

export default perf;
