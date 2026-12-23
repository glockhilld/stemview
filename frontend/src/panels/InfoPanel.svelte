<!-- Info panel: measuring (MeasurePanel.svelte), position of the shown DP (grid, pose-0 scan / ROI extent, frames, counts, server ms, locked) and
     the result tables of the dataset's analysis (rows and DP primitives highlight each other by key). -->
<script lang="ts">
  import type { Viewer } from "../state.svelte";
  import InfoTables from "../lib/ui/InfoTables.svelte";
  import Panel from "../lib/ui/Panel.svelte";
  import MeasurePanel from "./MeasurePanel.svelte";

  let { v }: { v: Viewer } = $props();
  const pos = $derived(v.position);
</script>

<Panel label="info" scroll>
  <h3 class="section-title">position</h3>
  <div class="pos mono" class:muted={!pos.detail}>
    {pos.where}
    {#if pos.detail}<br>{pos.detail}{#if v.locked}{" · "}<span class="hi">locked</span>{/if}{/if}
    {#if pos.merged}<br><span class="muted">overlay and tables: analysis of the merged data</span>{/if}
  </div>
  <MeasurePanel {v} />
  {#if v.roiNote}<div class="note">ROI: values per pixel only</div>{/if}
  {#if v.ds && v.tables.length}
    <div class="tables">
      <InfoTables tables={v.tables} calib={v.ds.calib} kUnit={v.kUnit} hoverKey={v.hoverKey}
                  onhoverkey={(k) => v.setHoverKey(k)} />
    </div>
  {/if}
  <p class="hint muted">press <kbd>?</kbd> for keys and mouse</p>
</Panel>

<style>
  .pos { font-size: var(--text-sm); line-height: 1.5; overflow-wrap: anywhere; }
  .note { color: var(--fg-muted); font-size: var(--text-sm); margin-top: 8px; }
  .tables { margin-top: 12px; }
  .hint { margin: auto 0 0; padding-top: 12px; font-size: var(--text-xs); }
</style>
