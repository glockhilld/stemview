<!-- Page layout: optional header row, then three columns (real space | diffraction | info) with draggable
     splitters. Left and centre share the space left of the info column (left fraction kept), the info column has
     a fixed width; both kept in localStorage under `storageKey`. -->
<script lang="ts" module>
  export interface ColumnSizes { leftFrac: number; right: number }
  export const DEFAULT_SIZES: ColumnSizes = { leftFrac: 1.15 / 2.15, right: 330 };   // M2: 1.15fr 1fr 330px

  export function loadSizes(key: string, fallback: ColumnSizes = DEFAULT_SIZES): ColumnSizes {
    try {
      const v = JSON.parse(localStorage.getItem(key) ?? "null");
      if (v && v.leftFrac > 0 && v.leftFrac < 1 && v.right > 0) return { leftFrac: +v.leftFrac, right: +v.right };
    } catch { /* fall through */ }
    return { ...fallback };
  }
</script>

<script lang="ts">
  import type { Snippet } from "svelte";
  import Splitter from "./Splitter.svelte";

  interface Props {
    header?: Snippet;
    left: Snippet;
    centre: Snippet;
    right: Snippet;
    storageKey?: string;
    defaults?: ColumnSizes;
    min?: [number, number, number];      // minimum column widths in px
  }
  let { header, left, centre, right, storageKey = "stemview.layout", defaults = DEFAULT_SIZES,
        min = [260, 260, 220] }: Props = $props();

  // svelte-ignore state_referenced_locally
  let sizes = $state(loadSizes(storageKey, defaults));
  let cols: HTMLDivElement;
  let leftEl: HTMLElement, centreEl: HTMLElement, rightEl: HTMLElement;
  let start = { left: 0, centre: 0, right: 0 };

  const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
  const gutter = () => parseFloat(getComputedStyle(cols).getPropertyValue("--gutter")) || 8;

  function measure() {
    start = { left: leftEl.offsetWidth, centre: centreEl.offsetWidth, right: rightEl.offsetWidth };
  }
  function dragLeft(dx: number) {
    const mid = start.left + start.centre;
    const l = clamp(start.left + dx, min[0], Math.max(min[0], mid - min[1]));
    sizes.leftFrac = clamp(l / mid, 0.02, 0.98);
  }
  function dragRight(dx: number) {
    const total = cols.clientWidth - 2 * gutter();
    sizes.right = Math.round(clamp(start.right - dx, min[2], Math.max(min[2], total - min[0] - min[1])));
  }
  function save() {
    try { localStorage.setItem(storageKey, JSON.stringify(sizes)); } catch { /* not kept */ }
  }
  function reset() { sizes = { ...defaults }; save(); }

  const template = $derived(
    `minmax(${min[0]}px, ${sizes.leftFrac}fr) var(--gutter) minmax(${min[1]}px, ${1 - sizes.leftFrac}fr) ` +
    `var(--gutter) ${sizes.right}px`);
</script>

<div class="layout">
  {#if header}<header class="layout-header">{@render header()}</header>{/if}
  <div class="cols" bind:this={cols} style:grid-template-columns={template}>
    <div class="col" bind:this={leftEl}>{@render left()}</div>
    <Splitter label="resize the left and centre columns" value={sizes.leftFrac * 100} min={0} max={100}
              onstart={measure} ondrag={dragLeft} onend={save} onreset={reset} />
    <div class="col" bind:this={centreEl}>{@render centre()}</div>
    <Splitter label="resize the right column" value={sizes.right} min={min[2]}
              onstart={measure} ondrag={dragRight} onend={save} onreset={reset} />
    <div class="col" bind:this={rightEl}>{@render right()}</div>
  </div>
</div>

<style>
  .layout { display: flex; flex-direction: column; height: 100%; min-height: 0; }
  .layout-header {
    display: flex; align-items: center; gap: 10px; flex: none; min-width: 0;
    height: 40px; padding: 0 var(--gutter) 0 12px; border-bottom: 1px solid var(--border); background: var(--card);
  }
  .cols { flex: 1; display: grid; min-height: 0; padding: var(--gutter); }
  .col { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
</style>
