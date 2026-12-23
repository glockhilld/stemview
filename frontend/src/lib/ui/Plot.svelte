<!-- A small curve plot (profiles, histograms): one or two curves over a shared x axis, optional log y, value readout
     under the pointer, and marks: vertical lines that can be dragged. -->
<script lang="ts">
  import type { Curve } from "../profile";
  import { niceLength } from "../profile";
  import { fmt } from "../units";
  import { onTheme } from "./theme";

  interface Props {
    curves: { curve: Curve; color?: string; label?: string }[];     // drawn in order, the first one last (on top)
    per?: number;                          // x unit per px of the curves
    unit?: string;
    log?: boolean;                         // y axis, unless there are negative values
    fill?: boolean;                        // area under the first curve
    marks?: number[];                      // x (in the curves' px)
    height?: number;
    label: string;                         // accessible name
    xtext?: (x: number) => string;         // readout of x (default: number and unit)
    axis?: (x: number) => string;          // tick label (default: the number)
    onmark?: (i: number, x: number, done: boolean) => void;
    ondblclick?: () => void;
  }
  let { curves, per = 1, unit = "", log: wantLog = false, fill = false, marks = [], height = 110, label, xtext, axis, onmark, ondblclick }: Props = $props();

  let cv: HTMLCanvasElement;
  let width = $state(240);
  let hover = $state<number | null>(null);
  let drag: number | null = null;
  let theme = $state(0);                 // the colours come from CSS variables: draw again when they change
  $effect(() => onTheme(() => { theme++; }));
  const PAD = { l: 4, r: 4, t: 4, b: 14 };

  const log = $derived(wantLog && curves.every(({ curve: c }) => !c.y.some((v) => v < 0)));
  const dom = $derived.by(() => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, pos = Infinity;
    for (const { curve: c } of curves) for (let i = 0; i < c.x.length; i++) {
      const y = c.y[i];
      if (!Number.isFinite(y)) continue;
      x0 = Math.min(x0, c.x[i]); x1 = Math.max(x1, c.x[i]);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y);
      if (y > 0) pos = Math.min(pos, y);
    }
    if (!(x1 > x0)) { x0 = 0; x1 = 1; }
    if (log) { y1 = Math.log10(Math.max(y1, 1e-30)); y0 = Math.max(Math.log10(Number.isFinite(pos) ? pos : 1), y1 - 6); }
    else if (fill || y0 > 0 && y0 < 0.5 * y1) y0 = Math.min(y0, 0);
    if (!(y1 > y0)) { y0 = (Number.isFinite(y0) ? y0 : 0) - 0.5; y1 = y0 + 1; }
    return { x0, x1, y0, y1 };
  });
  const X = (x: number) => PAD.l + ((x - dom.x0) / (dom.x1 - dom.x0)) * (width - PAD.l - PAD.r);
  const Y = (y: number) => {
    const v = log ? (y > 0 ? Math.log10(y) : -Infinity) : y;
    return PAD.t + (1 - Math.max(0, (v - dom.y0) / (dom.y1 - dom.y0))) * (height - PAD.t - PAD.b);
  };
  const toX = (px: number) => dom.x0 + ((px - PAD.l) / (width - PAD.l - PAD.r)) * (dom.x1 - dom.x0);

  $effect(() => {
    void theme;
    const c = cv.getContext("2d"), d = window.devicePixelRatio || 1;
    cv.width = Math.round(width * d); cv.height = Math.round(height * d);
    if (!c) return;
    const css = getComputedStyle(cv), fg = css.getPropertyValue("--fg-muted"), brand = css.getPropertyValue("--brand");
    c.scale(d, d);
    c.font = "10px ui-monospace, Menlo, monospace"; c.fillStyle = fg; c.strokeStyle = css.getPropertyValue("--border");
    const step = niceLength(((dom.x1 - dom.x0) * per * 60) / width) / per, dec = Math.max(0, -Math.floor(Math.log10(step * per) + 1e-9));
    c.textAlign = "center"; c.textBaseline = "bottom"; c.lineWidth = 1;
    for (let i = Math.ceil(dom.x0 / step); i * step <= dom.x1; i++) {
      const x = X(i * step);
      c.beginPath(); c.moveTo(x, PAD.t); c.lineTo(x, height - PAD.b); c.stroke();
      if (x > 14 && x < width - 14) c.fillText(axis ? axis(i * step) : (i * step * per).toFixed(dec), x, height);
    }
    for (let k = curves.length - 1; k >= 0; k--) {
      const { curve, color } = curves[k];
      c.beginPath(); c.strokeStyle = c.fillStyle = color ?? brand; c.lineWidth = 1.3;
      let on = false;
      for (let i = 0; i < curve.x.length; i++) {
        if (!Number.isFinite(curve.y[i])) { on = false; continue; }
        const x = X(curve.x[i]), y = Y(curve.y[i]);
        if (on) c.lineTo(x, y); else c.moveTo(x, y);
        on = true;
      }
      c.stroke();
      if (fill && k === 0 && curve.x.length) {
        c.lineTo(X(curve.x[curve.x.length - 1]), height - PAD.b); c.lineTo(X(curve.x[0]), height - PAD.b);
        c.globalAlpha = 0.25; c.fill(); c.globalAlpha = 1;
      }
    }
    c.strokeStyle = css.getPropertyValue("--warn"); c.lineWidth = 1.5;
    for (const m of marks) { const x = Math.min(width - 2, Math.max(2, X(m))); c.beginPath(); c.moveTo(x, 0); c.lineTo(x, height - PAD.b); c.stroke(); }
    if (hover != null) { c.strokeStyle = fg; c.lineWidth = 1; c.beginPath(); c.moveTo(X(hover), PAD.t); c.lineTo(X(hover), height - PAD.b); c.stroke(); }
  });

  /** The first curve's value nearest to x. */
  const nearest = (c: Curve, x: number) => {
    let a = 0, b = c.x.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (c.x[m] <= x) a = m; else b = m; }
    return x - c.x[a] <= c.x[b] - x ? a : b;
  };
  const text = $derived.by(() => {
    const c = curves[0]?.curve;
    if (hover == null || !c?.x.length) return "";
    const i = nearest(c, hover), x = c.x[i];
    return `${xtext ? xtext(x) : `${fmt(x * per)}${unit ? " " + unit : ""}`}: ${curves.map((q) => fmt(q.curve.y[nearest(q.curve, x)])).join(" | ")}`;
  });

  const at = (e: PointerEvent) => Math.min(dom.x1, Math.max(dom.x0, toX(e.clientX - cv.getBoundingClientRect().left)));
  function down(e: PointerEvent) {
    if (e.button !== 0 || !onmark || !marks.length) return;
    const x = e.clientX - cv.getBoundingClientRect().left, far = marks.map((m) => Math.abs(Math.min(width, Math.max(0, X(m))) - x));
    drag = far.indexOf(Math.min(...far));                          // the nearest mark comes along
    cv.setPointerCapture(e.pointerId);
    onmark(drag, at(e), false);
  }
  function move(e: PointerEvent) {
    hover = at(e);
    if (drag != null) onmark?.(drag, hover, false);
  }
  function up(e: PointerEvent) {
    if (drag == null) return;
    onmark?.(drag, at(e), true);
    drag = null;
  }
</script>

<div class="plot" bind:clientWidth={width}>
  <canvas bind:this={cv} style:height="{height}px" aria-label={label} class:grab={marks.length && onmark} onpointerdown={down} onpointermove={move}
          onpointerup={up} onpointercancel={up} onpointerleave={() => { hover = null; }} {ondblclick}></canvas>
  <div class="text mono">{text || (unit ? `x in ${unit}` : "")}</div>
</div>

<style>
  .plot { min-width: 0; }
  canvas { display: block; width: 100%; touch-action: none; }
  .grab { cursor: ew-resize; }
  .text { font-size: var(--text-xs); color: var(--fg-muted); min-height: 15px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
</style>
