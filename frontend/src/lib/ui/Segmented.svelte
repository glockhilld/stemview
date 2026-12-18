<!-- Segmented control (mutually exclusive toggle buttons): point / ROI, virtual detector tool. `value` bindable. -->
<script lang="ts" module>
  export interface SegOption<V> { value: V; label: string; title?: string; disabled?: boolean }
</script>

<script lang="ts" generics="T extends string | number">
  interface Props {
    options: SegOption<T>[];
    value: T;
    label: string;                       // accessible name of the group
    onchange?: (v: T) => void;
  }
  let { options, value = $bindable(), label, onchange }: Props = $props();

  function pick(v: T) {
    if (v === value) return;
    value = v;
    onchange?.(v);
  }
</script>

<div class="seg" role="group" aria-label={label}>
  {#each options as o (o.value)}
    <button type="button" class:on={o.value === value} aria-pressed={o.value === value} title={o.title}
            disabled={o.disabled} onclick={() => pick(o.value)}>{o.label}</button>
  {/each}
</div>

<style>
  .seg {
    display: inline-flex; flex: none; gap: 2px; padding: 2px; height: var(--h-control);
    background: var(--muted-bg); border-radius: var(--radius-sm); border: 1px solid var(--border);
  }
  .seg button {
    height: 100%; padding: 0 8px; border: 0; border-radius: 4px; box-shadow: none;
    background: transparent; color: var(--fg-muted); font-size: var(--text-sm);
  }
  .seg button:hover:not(:disabled) { background: transparent; color: var(--fg); }
  .seg button.on, .seg button.on:hover:not(:disabled) { background: var(--surface); color: var(--fg); box-shadow: var(--shadow); }
  .seg button.on { outline: 1px solid var(--border-input); outline-offset: -1px; }
  .seg button:focus-visible { outline: 2px solid var(--ring); outline-offset: 0; }
</style>
