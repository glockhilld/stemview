<!-- Labelled number input committing on change (Enter / blur / spinner), as the M2 inputs. Invalid or empty input
     reverts to `value`. `value` bindable. -->
<script lang="ts">
  interface Props {
    value: number | null;
    label?: string;                      // visible caption before the input
    ariaLabel?: string;
    suffix?: string;                     // after the input ("%", "×")
    title?: string;
    min?: number;
    max?: number;
    step?: number | "any";
    width?: string;                      // CSS width (default 64px)
    disabled?: boolean;
    onchange?: (v: number) => void;
  }
  let { value = $bindable(), label, ariaLabel, suffix, title, min, max, step = "any", width, disabled = false,
        onchange }: Props = $props();

  function changed(e: Event) {
    const el = e.currentTarget as HTMLInputElement, v = el.valueAsNumber;
    if (el.value.trim() === "" || !Number.isFinite(v)) { el.value = value == null ? "" : String(value); return; }
    value = v;
    onchange?.(v);
  }
</script>

<label class="field" {title}>
  {#if label}<span class="cap">{label}</span>{/if}
  <input type="number" value={value ?? ""} {min} {max} {step} {disabled} aria-label={label ? undefined : ariaLabel}
         style:width onchange={changed} />
  {#if suffix}<span class="cap">{suffix}</span>{/if}
</label>

<style>
  .field { display: inline-flex; align-items: center; gap: 4px; flex: none; }
  .cap { color: var(--fg-muted); font-size: var(--text-xs); }
</style>
