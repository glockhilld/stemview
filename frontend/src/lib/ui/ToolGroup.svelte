<!-- Related toolbar controls, with an optional caption and a separator before the group. -->
<script lang="ts">
  import type { Snippet } from "svelte";
  interface Props { children: Snippet; label?: string; caption?: boolean; title?: string; sep?: boolean; class?: string }
  // label: accessible name of the group, shown as a small caption unless caption = false
  let { children, label, caption = true, title, sep = false, class: cls = "" }: Props = $props();
</script>

<div class="tool-group {cls}" class:sep role="group" aria-label={label} {title}>
  {#if label && caption}<span class="cap">{label}</span>{/if}
  {@render children()}
</div>

<style>
  .tool-group { display: flex; align-items: center; gap: 4px; flex: none; min-width: 0; }
  .sep { padding-left: var(--gap); border-left: 1px solid var(--border); margin-left: 1px; }
  .cap { color: var(--fg-muted); font-size: var(--text-xs); margin-right: 1px; }
</style>
