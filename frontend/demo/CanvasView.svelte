<!-- Demo stand-in for lib/gl/ImageView: a plain 2D canvas, image fitted to the box, overlay drawn in image
     coordinates through a ViewInfo (scale = device px per image px, px(n) = n CSS px in image units). -->
<script lang="ts">
  import type { OverlayFn, PointerPos, ViewInfo } from "../src/lib/contracts";

  type Cb = (p: PointerPos, v: ViewInfo) => void;
  interface Props {
    image: HTMLCanvasElement | null;
    width: number;
    height: number;
    overlay?: OverlayFn;
    version?: unknown;                  // any change redraws
    cursor?: string;
    label: string;
    onhover?: (p: PointerPos | null, v: ViewInfo) => void;
    ondown?: Cb; onmove?: Cb; onup?: Cb; onclick?: Cb;
  }
  let { image, width, height, overlay, version = 0, cursor = "crosshair", label, onhover, ondown, onmove, onup,
        onclick }: Props = $props();

  let cv: HTMLCanvasElement;
  let W = $state(0), H = $state(0);
  const S = $derived(W && H ? Math.min(W / width, H / height) : 1);
  const tx = $derived((W - width * S) / 2), ty = $derived((H - height * S) / 2);
  const view = (): ViewInfo => ({ scale: S * (devicePixelRatio || 1), px: (n) => n / S, width, height });

  function draw() {
    if (!cv) return;
    const d = devicePixelRatio || 1, w = Math.round(W * d), h = Math.round(H * d);
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    const c = cv.getContext("2d")!;
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, w, h);
    if (!image) return;
    c.setTransform(S * d, 0, 0, S * d, tx * d, ty * d);
    c.imageSmoothingEnabled = false;
    c.drawImage(image, 0, 0);
    if (overlay) { c.save(); overlay(c, view()); c.restore(); }
  }
  $effect(() => { void [version, W, H, image, overlay]; draw(); });

  function pos(e: MouseEvent): PointerPos {
    const r = cv.getBoundingClientRect(), x = (e.clientX - r.left - tx) / S, y = (e.clientY - r.top - ty) / S;
    return { x, y, inside: x >= 0 && y >= 0 && x < width && y < height };
  }
  let down: { x: number; y: number; moved: boolean } | null = null;
  function pdown(e: PointerEvent) {
    if (e.button !== 0) return;
    cv.setPointerCapture(e.pointerId);
    down = { x: e.clientX, y: e.clientY, moved: false };
    ondown?.(pos(e), view());
  }
  function pmove(e: PointerEvent) {
    if (down) {
      if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 3) down.moved = true;
      onmove?.(pos(e), view());
    } else onhover?.(pos(e), view());
  }
  function pup(e: PointerEvent) {
    if (!down) return;
    if (down.moved) onup?.(pos(e), view()); else onclick?.(pos(e), view());
    down = null;
  }
</script>

<div class="view" bind:clientWidth={W} bind:clientHeight={H}>
  <canvas bind:this={cv} style:cursor aria-label={label} onpointerdown={pdown} onpointermove={pmove} onpointerup={pup}
          onpointerleave={() => { if (!down) onhover?.(null, view()); }}></canvas>
</div>

<style>
  .view { position: absolute; inset: 0; }
  canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
</style>
