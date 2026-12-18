<!-- Vertical splitter between two columns: drag (pointer capture) or focus + ArrowLeft / ArrowRight (Shift: x4),
     double click = reset. Reports the drag offset in CSS px from where the drag started. -->
<script lang="ts">
  interface Props {
    label: string;                       // accessible name ("resize the info panel")
    value?: number;                      // aria-valuenow (e.g. the column width in px)
    min?: number;
    max?: number;
    step?: number;                       // keyboard step in px (default 16)
    onstart?: () => void;
    ondrag: (dx: number) => void;
    onend?: () => void;
    onreset?: () => void;
  }
  let { label, value = 0, min = 0, max = 100000, step = 16, onstart, ondrag, onend, onreset }: Props = $props();

  let x0: number | null = null;
  let dragging = $state(false);

  function down(e: PointerEvent) {
    if (e.button !== 0) return;
    e.preventDefault();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    x0 = e.clientX; dragging = true;
    document.documentElement.classList.add("sv-col-resize");
    onstart?.();
  }
  function move(e: PointerEvent) { if (x0 != null) ondrag(e.clientX - x0); }
  function up() {
    if (x0 == null) return;
    x0 = null; dragging = false;
    document.documentElement.classList.remove("sv-col-resize");
    onend?.();
  }
  function key(e: KeyboardEvent) {
    const d = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
    if (!d) return;
    e.preventDefault(); e.stopPropagation();           // not a global shortcut
    onstart?.(); ondrag(d * step * (e.shiftKey ? 4 : 1)); onend?.();
  }
</script>

<!-- a focusable separator is a widget (ARIA window splitter) -->
<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
<div class="splitter" class:dragging role="separator" aria-orientation="vertical" aria-label={label}
     aria-valuenow={Math.round(value)} aria-valuemin={Math.round(min)} aria-valuemax={Math.round(max)} tabindex="0"
     onpointerdown={down} onpointermove={move} onpointerup={up} onpointercancel={up} onkeydown={key}
     ondblclick={() => onreset?.()} title="drag to resize · double click = reset"></div>

<style>
  .splitter {
    position: relative; width: var(--gutter); cursor: col-resize; touch-action: none;
    border-radius: 3px; outline-offset: -2px;
  }
  .splitter::after {
    content: ""; position: absolute; top: 8px; bottom: 8px; left: 50%; width: 2px; margin-left: -1px;
    border-radius: 1px; background: transparent; transition: background var(--transition);
  }
  .splitter:hover::after, .splitter.dragging::after, .splitter:focus-visible::after { background: var(--border-input); }
  :global(html.sv-col-resize), :global(html.sv-col-resize *) { cursor: col-resize !important; user-select: none; }
</style>
