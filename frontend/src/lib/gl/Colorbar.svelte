<!--
  Colorbar: the colormap's 256-entry LUT as a gradient between the lo / hi limits (with unit). The gradient is
  linear in the scaled value, as the image is; for log / sqrt the scale is named and the tooltip gives the
  value at the bar's middle.
-->
<script lang="ts">
  import type { Display } from "../contracts";
  import { lut, scaleValue, unscaleValue } from "./colormaps";

  interface Props {
    display: Display;
    unit?: string;
    /** Value formatter (default: the M2 client's compact format). */
    format?: (v: number) => string;
  }

  let { display, unit = "", format = fmt }: Props = $props();

  let canvas: HTMLCanvasElement;

  function fmt(v: number): string {
    if (v == null || v !== v) return "NaN";
    const a = Math.abs(v);
    return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(2) : +v.toPrecision(4) + "";
  }

  $effect(() => {
    const L = lut(display.cmap), c = canvas.getContext("2d");
    if (!c) return;
    const id = c.createImageData(256, 1);
    for (let i = 0; i < 256; i++) {
      id.data[4 * i] = L[3 * i]; id.data[4 * i + 1] = L[3 * i + 1]; id.data[4 * i + 2] = L[3 * i + 2];
      id.data[4 * i + 3] = 255;
    }
    c.putImageData(id, 0, 0);
  });

  const u = $derived(unit ? " " + unit : "");
  const mid = $derived(unscaleValue(
    (scaleValue(display.vmin, display.scale) + scaleValue(display.vmax, display.scale)) / 2, display.scale));
  const title = $derived(`${display.cmap}, ${display.scale} scale; middle of the bar = ${format(mid)}${u}`);
</script>

<div class="cbar" {title}>
  <span class="lo">{format(display.vmin)}{u}</span>
  <canvas bind:this={canvas} width="256" height="1"></canvas>
  <span class="hi">{format(display.vmax)}{u}</span>
  {#if display.scale !== "linear"}<span class="scale">{display.scale}</span>{/if}
</div>

<style>
  .cbar {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
    font: 11px/1.2 ui-monospace, Menlo, monospace;
    color: var(--fg-muted, inherit);
    white-space: nowrap;
  }
  canvas {
    flex: 1 1 128px;
    min-width: 48px;
    max-width: 256px;
    height: 10px;
    image-rendering: pixelated;
    border: 1px solid var(--border, rgba(128, 128, 128, 0.4));
    border-radius: 2px;
  }
  .scale { opacity: 0.7; }
</style>
