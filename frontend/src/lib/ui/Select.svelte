<!-- Labelled native select; flat options or option groups (layers grouped by layer group). `value` bindable. -->
<script lang="ts" module>
  export interface SelectOption { value: string; label: string; disabled?: boolean; title?: string }
  export interface SelectGroup { label: string; options: SelectOption[] }
</script>

<script lang="ts">
  interface Props {
    value: string;
    options?: SelectOption[];
    groups?: SelectGroup[];              // rendered after `options`
    label?: string;                      // visible caption before the select
    ariaLabel?: string;                  // accessible name when there is no caption
    title?: string;
    disabled?: boolean;
    width?: string;                      // CSS width / max-width of the select
    maxWidth?: string;
    onchange?: (v: string) => void;
  }
  let { value = $bindable(), options = [], groups = [], label, ariaLabel, title, disabled = false, width, maxWidth,
        onchange }: Props = $props();

  // A choice made with the mouse gives the focus back to the page, so that the arrow keys move the selection on the
  // map again instead of stepping through this select. Keyboard use keeps the focus.
  let byPointer = false;

  function changed(e: Event) {
    const el = e.currentTarget as HTMLSelectElement;
    value = el.value;
    onchange?.(value);
    if (byPointer) el.blur();
    byPointer = false;
  }
</script>

{#snippet sel()}
  <select {value} {title} {disabled} aria-label={label ? undefined : ariaLabel} style:width style:max-width={maxWidth}
          onpointerdown={() => { byPointer = true; }} onkeydown={() => { byPointer = false; }} onchange={changed}>
    {#each options as o (o.value)}
      <option value={o.value} disabled={o.disabled} title={o.title} selected={o.value === value}>{o.label}</option>
    {/each}
    {#each groups as g (g.label)}
      <optgroup label={g.label}>
        {#each g.options as o (o.value)}
          <option value={o.value} disabled={o.disabled} title={o.title} selected={o.value === value}>{o.label}</option>
        {/each}
      </optgroup>
    {/each}
  </select>
{/snippet}

{#if label}
  <label class="field" {title}><span class="cap">{label}</span>{@render sel()}</label>
{:else}
  {@render sel()}
{/if}

<style>
  .field { display: inline-flex; align-items: center; gap: 4px; min-width: 0; }
  .cap { color: var(--fg-muted); font-size: var(--text-xs); flex: none; }
  select { font-size: var(--text-sm); }
</style>
