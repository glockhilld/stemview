<!-- One row of controls; wraps only with class="wrap". Group controls with ToolGroup, put rarely used ones in a Popover, and give
     text that may be long the `.grow` (takes the free space) or `.shrink` (own width) class: it gives way with an
     ellipsis. Other children keep their size; selects shrink down to 72 px. -->
<script lang="ts">
  import type { Snippet } from "svelte";
  interface Props { children: Snippet; label?: string; class?: string }
  let { children, label, class: cls = "" }: Props = $props();
</script>

<div class="toolbar {cls}" role="group" aria-label={label}>{@render children()}</div>

<style>
  .toolbar {
    display: flex; flex-wrap: nowrap; align-items: center; gap: var(--gap);
    min-width: 0; min-height: calc(var(--h-control) + 4px); padding: 1px 1px;
    font-size: var(--text-sm); white-space: nowrap;
  }
  .toolbar.wrap { flex-wrap: wrap; row-gap: 4px; }
  /* controls keep their size; selects and .grow text give way (ellipsis) when space runs out */
  .toolbar > :global(*) { flex-shrink: 0; }
  .toolbar > :global(select), .toolbar > :global(.field:has(> select)) { flex-shrink: 1; min-width: 72px; }
  .toolbar > :global(.field > select) { min-width: 0; flex: 1 1 auto; }
  .toolbar :global(.grow) { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
  .toolbar :global(.shrink) { flex: 0 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
  .toolbar :global(.spacer) { flex: 1 1 auto; }
</style>
