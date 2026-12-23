<!-- Labelled range input: `oninput` while it moves, `onchange` once when it is let go (or moved with the keys), also at
     the value it started from, for which the browser reports no change. -->
<script lang="ts">
  interface Props {
    value: number;
    label: string;
    text?: string;                       // the value as shown (default: the number)
    title?: string;
    min: number;
    max: number;
    step?: number;
    disabled?: boolean;
    oninput?: (v: number) => void;
    onchange?: (v: number) => void;
  }
  let { value, label, text, title, min, max, step = 1, disabled = false, oninput, onchange }: Props = $props();
  let moved = false;
  const read = (e: Event) => (e.currentTarget as HTMLInputElement).valueAsNumber;
  function done(v: number) { moved = false; onchange?.(v); }
  function released(e: Event) {
    const v = read(e);
    setTimeout(() => { if (moved) done(v); });       // after the browser's own change event, if there is one
  }
</script>

<label class="field" {title}>
  <span class="cap">{label}</span>
  <!-- min, max and step before value: the browser clamps a value to the limits it has at that moment -->
  <input type="range" {min} {max} {step} {value} {disabled} oninput={(e) => { moved = true; oninput?.(read(e)); }}
         onchange={(e) => done(read(e))} onpointerup={released} onpointercancel={released} onblur={released} />
  <span class="mono val">{text ?? value}</span>
</label>

<style>
  .field { display: flex; align-items: center; gap: 6px; }
  .cap { color: var(--fg-muted); font-size: var(--text-xs); min-width: 56px; }
  input { flex: 1; min-width: 120px; accent-color: var(--brand); }
  .val { font-size: var(--text-xs); min-width: 60px; text-align: right; }
</style>
