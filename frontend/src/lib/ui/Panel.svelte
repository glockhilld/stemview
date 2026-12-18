<!-- A card: the real-space, diffraction and info panels. Children stack vertically (toolbars, view, readout). -->
<script lang="ts">
  import type { Snippet } from "svelte";
  interface Props { children: Snippet; label?: string; scroll?: boolean; class?: string }
  let { children, label, scroll = false, class: cls = "" }: Props = $props();
</script>

<section class="panel {cls}" class:scroll aria-label={label}>{@render children()}</section>

<style>
  .panel {
    flex: 1; display: flex; flex-direction: column; gap: 4px; min-width: 0; min-height: 0; padding: 6px;
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); box-shadow: var(--shadow);
  }
  .scroll { overflow-y: auto; padding: 8px 10px; }
</style>
