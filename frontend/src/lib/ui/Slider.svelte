<!-- Labelled range input: `oninput` while it moves, `onchange` when it is let go (or moved with the keys). -->
<script lang="ts">
  interface Props {
    value: number;
    label: string;
    text?: string;                       // the value as shown (default: the number)
    title?: string;
    min: number;
    max: number;
    step?: number;
    oninput?: (v: number) => void;
    onchange?: (v: number) => void;
  }
  let { value, label, text, title, min, max, step = 1, oninput, onchange }: Props = $props();
  const read = (e: Event) => (e.currentTarget as HTMLInputElement).valueAsNumber;
</script>

<label class="field" {title}>
  <span class="cap">{label}</span>
  <input type="range" {value} {min} {max} {step} oninput={(e) => oninput?.(read(e))} onchange={(e) => onchange?.(read(e))} />
  <span class="mono val">{text ?? value}</span>
</label>

<style>
  .field { display: flex; align-items: center; gap: 6px; }
  .cap { color: var(--fg-muted); font-size: var(--text-xs); min-width: 56px; }
  input { flex: 1; min-width: 120px; accent-color: var(--brand); }
  .val { font-size: var(--text-xs); min-width: 60px; text-align: right; }
</style>
