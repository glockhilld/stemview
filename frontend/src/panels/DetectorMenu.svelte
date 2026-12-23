<!-- More about the virtual detector: a segment of the ring, and shapes added to or subtracted from the one drawn. -->
<script lang="ts">
  import Icon from "../lib/ui/Icon.svelte";
  import NumberField from "../lib/ui/NumberField.svelte";
  import Popover from "../lib/ui/Popover.svelte";
  import { detectorText } from "../lib/units";
  import type { Viewer } from "../state.svelte";

  let { v }: { v: Viewer } = $props();
  const ring = $derived(v.det?.kind === "ring" ? v.det : null);
  const seg = $derived({ a0: ring?.a0 ?? 0, a1: ring?.a1 ?? 360 });
</script>

<Popover ariaLabel="combine detectors" title="part of a ring; add or subtract shapes" heading="detector" class="ghost icon" chevron={false}>
  {#snippet trigger()}<Icon name="sliders" />{/snippet}
  {#if ring}
    <div class="row" title="only this part of the ring; angles from kx (right) towards ky (down)">
      <NumberField label="ring from" suffix="°" width="60px" value={seg.a0} onchange={(a) => v.setSegment({ a0: a, a1: seg.a1 })} />
      <NumberField label="to" suffix="°" width="60px" value={seg.a1} onchange={(a) => v.setSegment({ a0: seg.a0, a1: a })} />
      {#if ring.a1 != null}<button type="button" class="ghost" onclick={() => v.setSegment(null)}>full</button>{/if}
    </div>
  {/if}
  {#each v.parts as p, i (i)}
    <div class="row"><span class="mono grow">{p.weight < 0 ? "−" : "+"} {v.ds ? detectorText(p.det, v.ds.calib, v.kUnit) : ""}</span>
      <button type="button" class="ghost icon" aria-label="remove this shape" onclick={() => v.removePart(i)}><Icon name="close" /></button></div>
  {/each}
  <div class="row">
    <button type="button" disabled={!v.det && !v.parts.length} title="keep this shape and draw another one that is added" onclick={() => v.addPart(1)}>+ add shape</button>
    <button type="button" disabled={!v.det && !v.parts.length} title="keep this shape and draw another one that is subtracted" onclick={() => v.addPart(-1)}>− subtract shape</button>
  </div>
  {#if v.parts.length && !v.det}<div class="muted">draw the next shape ({v.sign < 0 ? "subtracted" : "added"}) on the DP</div>{/if}
</Popover>

<style>
  .row { display: flex; align-items: center; gap: 6px; }
  .grow { flex: 1; font-size: var(--text-xs); }
  .muted { font-size: var(--text-xs); }
</style>
