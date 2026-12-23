// LRU cache of decoded DPs, keyed by query (grid rect + poses + inpaint, reduction, mask). Bounded by entry count and by bytes
// (a 1024x1024 detector makes 4 MB frames).

import type { DpFrame, DpQuery } from "./contracts";

export const DEFAULT_CACHE_SIZE = 64;
export const DEFAULT_CACHE_BYTES = 256 * 1024 * 1024;

/** Cache key of a query: the rect as requested, poses (null = all, else the list as given) and inpaint. */
export function dpKey(q: DpQuery): string {
  const { y0, y1, x0, x1 } = q.rect;
  return `${y0},${y1},${x0},${x1}|${q.poses === null ? "*" : q.poses.join(",")}|${q.inpaint ? 1 : 0}` + (q.reduce ? `|${q.reduce}` : "") + (q.mask ? `|${q.mask}` : "");
}

function frameBytes(f: DpFrame): number {
  return f.image.byteLength + f.hist.counts.byteLength + 1024;
}

export class DpCache {
  private map = new Map<string, DpFrame>();
  private used = 0;

  constructor(readonly maxEntries: number = DEFAULT_CACHE_SIZE, readonly maxBytes: number = DEFAULT_CACHE_BYTES) {}

  get size(): number { return this.map.size; }
  get bytes(): number { return this.used; }

  has(key: string): boolean { return this.map.has(key); }

  /** The frame for `key` (marked most recently used), or undefined. */
  get(key: string): DpFrame | undefined {
    const f = this.map.get(key);
    if (f) { this.map.delete(key); this.map.set(key, f); }
    return f;
  }

  set(key: string, f: DpFrame): void {
    if (this.maxEntries <= 0) return;
    const old = this.map.get(key);
    if (old) { this.used -= frameBytes(old); this.map.delete(key); }
    this.map.set(key, f);
    this.used += frameBytes(f);
    for (const [k, v] of this.map) {                      // oldest first
      if (this.map.size <= this.maxEntries && (this.used <= this.maxBytes || this.map.size === 1)) break;
      this.map.delete(k);
      this.used -= frameBytes(v);
    }
  }

  delete(key: string): void {
    const f = this.map.get(key);
    if (f) { this.map.delete(key); this.used -= frameBytes(f); }
  }

  clear(): void { this.map.clear(); this.used = 0; }

  keys(): string[] { return [...this.map.keys()]; }
}
