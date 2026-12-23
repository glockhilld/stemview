<!--
  Zoomable / pannable float image: WebGL2 canvas (image) under a Canvas2D canvas (overlay + pointer events),
  one shared transform (screen = scale * image + offset, CSS px). Image pixel (i, j) covers [j, j+1] x [i, i+1].
  Mouse: wheel (or Safari trackpad pinch) = zoom at the cursor, right / middle drag or Shift+drag = pan,
  double click = fit. Left button: ondown, then either onmove* (only once the pointer moved more than
  DRAG_THRESHOLD CSS px) and onup, or onclick (released without drag): exactly one of onup / onclick per
  ondown. onhover while no button is down (also outside the image: see `inside`); onhover(null) on leave. Redraws are requestAnimationFrame-coalesced; the image is uploaded once per new
  `image` object (pass a new object to show data changed in place).
-->
<script lang="ts">
  import { onMount, untrack } from "svelte";
  import type { Display, ImageData2D, ImageViewProps, PointerPos, ViewInfo } from "../contracts";
  import { ImageRenderer, type DrawStats } from "./renderer";
  import {
    DRAG_THRESHOLD, deviceMatrix, fitTransform, keepCentre, panBy, pointerPos, viewInfo as makeViewInfo,
    wheelFactor, zoomAt, type Transform,
  } from "./transform";

  interface Props extends ImageViewProps {
    /** Debug: wait for the GPU (1-pixel readPixels) inside the timed draw, so `ondrawn` includes GPU time. */
    syncTiming?: boolean;
    /** Debug: per-frame timing breakdown, called after `ondrawn`. */
    onstats?: (s: DrawStats) => void;
    /** A left-button gesture was cancelled by the browser before it became a drag (no onup / onclick). */
    oncancel?: () => void;
  }

  let {
    image, display, overlay, overlayVersion = 0, cursor = "crosshair", largest = false,
    onhover, ondown, onmove, onup, onclick, ondrawn, syncTiming = false, onstats, oncancel,
  }: Props = $props();

  let glCanvas: HTMLCanvasElement;
  let ovCanvas: HTMLCanvasElement;
  let message = $state<string | null>(null);
  let reduced = $state(false);          // `largest` is at work: say so

  // Plain (non-reactive) render state: nothing below should trigger Svelte updates.
  let r: ImageRenderer | null = null;
  let ctx: CanvasRenderingContext2D | null = null;
  let t: Transform = { scale: 1, ox: 0, oy: 0 };
  let isFit = true;                     // transform = fit (refit on resize) until the user zooms / pans
  let needFit = true;                   // fit as soon as the view has a size
  let cssW = 0, cssH = 0, devW = 0, devH = 0;
  let cur: ImageData2D | null = null;
  let imgW = 0, imgH = 0;
  let disp: Display = { cmap: "gray", vmin: 0, vmax: 1, scale: "linear" };
  let dirtyImage = false, dirtyGL = false, dirtyOverlay = false, dirtyTransform = false, dirtyDisplay = false;
  let raf = 0;

  // ------------------------------------------------------------------ props -> dirty flags
  $effect(() => {
    const img = image;
    untrack(() => setImage(img));
  });
  $effect(() => {
    const d = { cmap: display.cmap, vmin: display.vmin, vmax: display.vmax, scale: display.scale };
    untrack(() => { disp = d; dirtyGL = dirtyDisplay = true; schedule(); });
  });
  $effect(() => {
    void overlay; void overlayVersion;
    untrack(() => { dirtyOverlay = true; schedule(); });
  });

  function setImage(img: ImageData2D | null) {
    const had = cur !== null, w0 = imgW, h0 = imgH;
    cur = img;
    imgW = img ? img.width : 0;
    imgH = img ? img.height : 0;
    if (img && (!had || imgW !== w0 || imgH !== h0)) needFit = true;   // a new size (or after null) refits
    if (needFit && img) applyFit();
    dirtyImage = dirtyGL = dirtyOverlay = true;
    schedule();
  }

  function applyFit() {
    if (!imgW || !cssW) return;           // no image or no size yet: fit once both exist
    t = fitTransform(cssW, cssH, imgW, imgH);
    isFit = true; needFit = false;
    dirtyGL = dirtyOverlay = dirtyTransform = true;
  }

  function setT(nt: Transform) {
    t = nt; isFit = false;
    dirtyGL = dirtyOverlay = dirtyTransform = true;
    schedule();
  }

  // ------------------------------------------------------------------ API (bind:this)
  /** Whole image visible and centred. */
  export function fit(): void { applyFit(); schedule(); }
  /** Redraw image and overlay (no re-upload). */
  export function redraw(): void { dirtyGL = dirtyOverlay = true; schedule(); }
  /** Draws pending changes now instead of at the next animation frame (after `flushSync()` has applied new
   *  props), so that an input's result is drawn when its handler returns. */
  export function flush(): void { frame(); }
  /** Current ViewInfo (for hit testing outside the overlay callback, e.g. DrawModule.keyAt). */
  export function viewInfo(): ViewInfo { return makeViewInfo(t, imgW, imgH, cssW, cssH); }
  /** The part of the image inside the view, in whole image pixels (end-exclusive), or null without an image. */
  export function visibleRect(): { x0: number; y0: number; x1: number; y1: number } | null {
    if (!imgW || !imgH || !cssW || !cssH) return null;
    const clamp = (v: number, hi: number) => Math.min(hi, Math.max(0, v));
    const x0 = clamp(Math.floor(-t.ox / t.scale), imgW), x1 = clamp(Math.ceil((cssW - t.ox) / t.scale), imgW);
    const y0 = clamp(Math.floor(-t.oy / t.scale), imgH), y1 = clamp(Math.ceil((cssH - t.oy) / t.scale), imgH);
    return x1 > x0 && y1 > y0 ? { x0, y0, x1, y1 } : null;
  }
  /** Current transform (CSS px) and whether it is the fit. */
  export function getTransform(): Transform & { fit: boolean } { return { ...t, fit: isFit }; }
  /** Sets the transform (e.g. restoring a view or syncing two views); counts as a user zoom / pan. */
  export function setTransform(nt: Transform): void { setT({ scale: nt.scale, ox: nt.ox, oy: nt.oy }); }
  /** Image coordinates of a client (viewport) position. */
  export function toImage(clientX: number, clientY: number): PointerPos {
    const b = ovCanvas.getBoundingClientRect();
    return pointerPos(t, clientX - b.left, clientY - b.top, imgW, imgH);
  }
  /** Debug: draws synchronously and returns the image layer's pixels (RGBA rows from the top, device px) with
   *  the transform used (kx, ky = device px per CSS px). */
  export function snapshot() {
    dirtyGL = true;
    frame();
    const px = r ? r.readPixels() : { data: new Uint8Array(0), width: 0, height: 0 };
    return { ...px, kx: devW / cssW, ky: devH / cssH, t: { ...t } };
  }
  /** Debug: loses the WebGL context and restores it after `ms`. */
  export function simulateContextLoss(ms = 500): boolean { return r?.simulateContextLoss(ms) ?? false; }

  // ------------------------------------------------------------------ drawing
  function schedule() {
    if (!raf) raf = requestAnimationFrame(frame);
  }

  function frame() {
    if (raf) { cancelAnimationFrame(raf); raf = 0; }
    if (!r || !ctx || !devW || !devH) return;
    if (!dirtyImage && !dirtyGL && !dirtyOverlay) return;
    const t0 = performance.now();
    const stats: DrawStats = {
      total: 0, upload: 0, gl: 0, overlay: 0, image: dirtyImage, display: dirtyDisplay,
      transform: dirtyTransform, overlayOnly: !dirtyImage && !dirtyGL,
    };
    if (dirtyImage) {
      stats.upload = r.setImage(cur);
      dirtyImage = false; dirtyGL = true;
      if (message !== r.message) message = r.message;
    }
    const kx = devW / cssW, ky = devH / cssH;
    if (dirtyGL) {
      const a = performance.now();
      r.render({ width: devW, height: devH, kx, ky, t, display: disp, largest }, syncTiming);
      const less = largest && !!cur && t.scale * kx < 1;
      if (less !== reduced) reduced = less;
      stats.gl = performance.now() - a;
      dirtyGL = false;
    }
    if (dirtyOverlay) {
      const a = performance.now();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, devW, devH);
      if (cur && overlay) {
        ctx.save();
        ctx.setTransform(...deviceMatrix(t, kx, ky));
        ctx.imageSmoothingEnabled = false;
        try {
          overlay(ctx, viewInfo());
        } catch (e) {
          console.error("overlay:", e);
        }
        ctx.restore();
      }
      stats.overlay = performance.now() - a;
      dirtyOverlay = false;
    }
    dirtyTransform = dirtyDisplay = false;
    stats.total = performance.now() - t0;
    ondrawn?.(stats.total);
    onstats?.(stats);
  }

  // ------------------------------------------------------------------ size
  function resize(w: number, h: number, dw: number, dh: number) {
    if (w <= 0 || h <= 0 || dw <= 0 || dh <= 0) return;
    if (w === cssW && h === cssH && dw === devW && dh === devH) return;
    const w0 = cssW, h0 = cssH;
    cssW = w; cssH = h;
    if (dw !== devW || dh !== devH) {
      devW = dw; devH = dh;
      glCanvas.width = ovCanvas.width = dw;          // clears both canvases: redraw at once, below
      glCanvas.height = ovCanvas.height = dh;
    }
    if (needFit || isFit) applyFit();
    else if (w0 > 0) { t = keepCentre(t, w0, h0, w, h); dirtyTransform = true; }
    dirtyGL = dirtyOverlay = true;
    frame();                                          // in the ResizeObserver callback: no blank frame
  }

  onMount(() => {
    ctx = ovCanvas.getContext("2d");
    r = new ImageRenderer(glCanvas, {
      lost: () => { message = r?.message ?? null; },
      restored: () => { message = r?.message ?? null; dirtyImage = dirtyGL = true; schedule(); },
    });
    message = r.message;

    const ro = new ResizeObserver((entries) => {
      const e = entries[entries.length - 1];
      const w = e.contentRect.width, h = e.contentRect.height;
      const dp = e.devicePixelContentBoxSize?.[0];
      const d = window.devicePixelRatio || 1;
      resize(w, h, dp ? dp.inlineSize : Math.round(w * d), dp ? dp.blockSize : Math.round(h * d));
    });
    try { ro.observe(glCanvas, { box: "device-pixel-content-box" }); } catch { ro.observe(glCanvas); }

    // Safari has no device-pixel-content-box: follow devicePixelRatio changes (moving between screens)
    let mq: MediaQueryList | null = null;
    const onDpr = () => {
      const d = window.devicePixelRatio || 1;
      resize(cssW, cssH, Math.round(cssW * d), Math.round(cssH * d));
      watchDpr();
    };
    const watchDpr = () => {
      mq?.removeEventListener("change", onDpr);
      mq = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
      mq.addEventListener("change", onDpr);
    };
    watchDpr();

    const offEvents = bindPointer();
    return () => {
      offEvents();
      ro.disconnect();
      mq?.removeEventListener("change", onDpr);
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      r?.dispose();
      r = null;
    };
  });

  // ------------------------------------------------------------------ pointer
  function bindPointer(): () => void {
    const cv = ovCanvas;
    let pan: { id: number; x: number; y: number } | null = null;
    let down: { id: number; x: number; y: number; moved: boolean } | null = null;
    let pinch = 1;
    const local = (e: MouseEvent) => {
      const b = cv.getBoundingClientRect();
      return { sx: e.clientX - b.left, sy: e.clientY - b.top };
    };
    const pos = (e: MouseEvent): PointerPos => {
      const { sx, sy } = local(e);
      return pointerPos(t, sx, sy, imgW, imgH);
    };
    const capture = (e: PointerEvent) => { try { cv.setPointerCapture(e.pointerId); } catch { /* gone */ } };
    const release = (e: PointerEvent) => {
      try { if (cv.hasPointerCapture(e.pointerId)) cv.releasePointerCapture(e.pointerId); } catch { /* gone */ }
    };

    const on: [string, (e: never) => void, AddEventListenerOptions?][] = [
      ["contextmenu", (e: MouseEvent) => e.preventDefault()],
      ["mousedown", (e: MouseEvent) => { if (e.button === 1) e.preventDefault(); }],   // no autoscroll
      ["wheel", (e: WheelEvent) => {
        e.preventDefault();
        if (!imgW) return;
        const { sx, sy } = local(e);
        setT(zoomAt(t, sx, sy, wheelFactor(e.deltaY, e.deltaMode, cssH)));
      }, { passive: false }],
      ["dblclick", (e: MouseEvent) => { e.preventDefault(); fit(); }],
      // Safari / WKWebView (macOS desktop app): trackpad pinch arrives as gesture events, not ctrl+wheel;
      // without this the whole page would zoom
      ["gesturestart", (e: MouseEvent & { scale: number }) => { e.preventDefault(); pinch = e.scale || 1; }],
      ["gesturechange", (e: MouseEvent & { scale: number }) => {
        e.preventDefault();
        const f = (e.scale || 1) / pinch;
        pinch = e.scale || 1;
        if (!imgW || !(f > 0)) return;
        const { sx, sy } = local(e);
        setT(zoomAt(t, sx, sy, f));
      }],
      ["gestureend", (e: Event) => e.preventDefault()],
      ["pointerdown", (e: PointerEvent) => {
        if (pan || down) return;                                   // one gesture at a time
        if (e.button === 1 || e.button === 2 || (e.button === 0 && e.shiftKey)) {
          capture(e);
          pan = { id: e.pointerId, x: e.clientX, y: e.clientY };
          return;
        }
        if (e.button !== 0) return;
        capture(e);
        down = { id: e.pointerId, x: e.clientX, y: e.clientY, moved: false };
        ondown?.(pos(e), e);
      }],
      ["pointermove", (e: PointerEvent) => {
        if (pan) {
          if (e.pointerId !== pan.id) return;
          setT(panBy(t, e.clientX - pan.x, e.clientY - pan.y));     // incremental: a wheel zoom may intervene
          pan.x = e.clientX; pan.y = e.clientY;
          return;
        }
        if (down) {
          if (e.pointerId !== down.id) return;
          if (!down.moved && Math.hypot(e.clientX - down.x, e.clientY - down.y) > DRAG_THRESHOLD) down.moved = true;
          if (down.moved) onmove?.(pos(e), e);
          return;
        }
        onhover?.(pos(e));
      }],
      ["pointerup", (e: PointerEvent) => {
        if (pan && e.pointerId === pan.id) { pan = null; release(e); return; }
        if (!down || e.pointerId !== down.id) return;
        const moved = down.moved, p = pos(e);
        down = null;
        release(e);
        if (moved) onup?.(p, e); else onclick?.(p, e);
      }],
      ["pointercancel", (e: PointerEvent) => {
        if (pan && e.pointerId === pan.id) pan = null;
        if (down && e.pointerId === down.id) {
          const moved = down.moved;
          down = null;
          if (moved) onup?.(pos(e), e); else oncancel?.();
        }
      }],
      ["pointerleave", () => { if (!down && !pan) onhover?.(null); }],
    ];
    for (const [type, fn, opt] of on) cv.addEventListener(type, fn as EventListener, opt);
    return () => { for (const [type, fn, opt] of on) cv.removeEventListener(type, fn as EventListener, opt); };
  }
</script>

<div class="view">
  <canvas class="gl" bind:this={glCanvas}></canvas>
  <canvas class="ov" bind:this={ovCanvas} style:cursor></canvas>
  {#if message}<div class="msg" role="alert">{message}</div>{/if}
  {#if reduced && image}<span class="reduced" title="zoomed out: a screen pixel shows the largest of the values under it, so that sharp spots stay visible; readouts and exports use the values themselves">max</span>{/if}
</div>

<style>
  .view {
    position: relative;
    width: 100%;
    height: 100%;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
    background: var(--view-bg, #15161a);
    user-select: none;
    -webkit-user-select: none;
  }
  canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
  }
  .ov { touch-action: none; }
  .reduced {
    position: absolute; right: 6px; bottom: 6px; padding: 1px 5px; border-radius: 4px; cursor: help;
    font: 10px/1.3 system-ui, sans-serif; color: #fff; background: rgba(0, 0, 0, .6);
  }
  .msg {
    position: absolute;
    inset: auto 12px 12px 12px;
    padding: 8px 10px;
    border-radius: 6px;
    background: rgba(20, 20, 24, 0.85);
    color: #f3c969;
    font: 12px/1.4 system-ui, sans-serif;
    pointer-events: none;
  }
</style>
