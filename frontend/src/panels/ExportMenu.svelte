<!-- Export popover of a panel: PNG of the map / DP as displayed (whole image or the visible part, 1-8 output pixels
     per image pixel, with or without overlays and colorbar) or its float32 data as .npy. -->
<script lang="ts">
  import { untrack } from "svelte";
  import type { OverlayFn } from "../lib/contracts";
  import { type Crop, download, npy, renderPng } from "../lib/export";
  import Icon from "../lib/ui/Icon.svelte";
  import Popover from "../lib/ui/Popover.svelte";
  import Segmented from "../lib/ui/Segmented.svelte";
  import Toggle from "../lib/ui/Toggle.svelte";
  import { command, type ExportTarget, exportSubject } from "../exporting";
  import type { Viewer } from "../state.svelte";

  interface Props {
    v: Viewer;
    target: ExportTarget;
    overlay: OverlayFn;
    visibleRect: () => Crop | null;       // the view's visible part (ImageView.visibleRect)
    scale?: number;                        // default output pixels per image pixel
  }
  let { v, target, overlay, visibleRect, scale: scale0 = 1 }: Props = $props();

  let open = $state(false);
  let scale = $state(untrack(() => String(scale0)));        // the default; the user changes it
  let visibleOnly = $state(false);
  let withOverlay = $state(true);
  let withColorbar = $state(true);
  let busy = $state(false);
  let message = $state("");

  const crop = $derived.by(() => { void open; return visibleOnly ? visibleRect() : null; });
  const subject = $derived(open ? exportSubject(v, target, crop) : null);
  const cli = $derived(open ? command(v, target) : null);
  async function copy() {
    await navigator.clipboard.writeText(cli!);
    message = "copied; CONFIG stands for the config or data file" + (target === "map" && v.live?.com ? ", which must hold the calibration in use" : "");
  }
  const size = $derived.by(() => {
    if (!subject) return "";
    const s = +scale, w = (crop ? crop.x1 - crop.x0 : subject.image.width) * s;
    const h = (crop ? crop.y1 - crop.y0 : subject.image.height) * s;
    return `${w} × ${h} px`;
  });

  async function png() {
    if (!subject) return;
    busy = true; message = "";
    try {
      const blob = await renderPng(subject.image, subject.display, {
        scale: +scale, crop, overlay: withOverlay ? overlay : null,
        colorbar: withColorbar ? { unit: subject.unit } : null,
        meta: { ...subject.meta, scale: +scale, overlay: withOverlay, version: v.status.server?.version ?? null },
      });
      download(blob, subject.name + ".png");
      message = `saved ${subject.name}.png`;
    } catch (e) {
      message = e instanceof Error ? e.message : String(e);
    } finally {
      busy = false;
    }
  }

  function data() {
    if (!subject) return;
    download(npy(subject.image, crop), subject.name + ".npy");
    message = `saved ${subject.name}.npy (float32, numpy.load)`;
  }
</script>

<Popover ariaLabel={`export the ${target === "map" ? "map" : "diffraction pattern"}`} heading={`export ${target === "map" ? "map" : "DP"}`}
         title="export as PNG (as displayed) or as data (.npy)" class="ghost icon" chevron={false} align="end"
         bind:open>
  {#snippet trigger()}<Icon name="download" />{/snippet}
  {#if subject}
    <Segmented label="PNG size" value={scale} onchange={(s) => { scale = s; }} options={[
      { value: "1", label: "×1", title: "one output pixel per image pixel" },
      { value: "2", label: "×2" }, { value: "4", label: "×4" }, { value: "8", label: "×8" }]} />
    <Toggle label="visible part only" checked={visibleOnly} onchange={(on) => { visibleOnly = on; }}
            title="only the zoomed-in part shown in the view, instead of the whole image" />
    <Toggle label="overlays" checked={withOverlay} onchange={(on) => { withOverlay = on; }}
            title={target === "map" ? "the selection, as shown" : "overlays as shown: plugin groups, centre, k axes, mask, detector"} />
    <Toggle label="colorbar" checked={withColorbar} onchange={(on) => { withColorbar = on; }}
            title="colormap with the display limits and unit below the image" />
    <div class="name mono" title="file name">{subject.name}.png · {size}</div>
    <div class="row">
      <button type="button" class="primary" disabled={busy} onclick={png}
              title="PNG with the view's colormap and contrast; settings and calibration are stored in the file">PNG</button>
      <button type="button" disabled={busy} onclick={data}
              title="the values themselves (float32, shape height × width), for numpy.load">data .npy</button>
      {#if cli}<button type="button" class="ghost" onclick={copy} title={`the command that computes the same without a browser:\n${cli}`}>copy command</button>{/if}
    </div>
    {#if message}<div class="msg muted">{message}</div>{/if}
  {:else}
    <span class="muted">nothing to export yet</span>
  {/if}
</Popover>

<style>
  .row { display: flex; gap: 6px; }
  .name { font-size: var(--text-sm); color: var(--muted-fg); max-width: 300px; overflow-wrap: anywhere; }
  .msg { font-size: var(--text-sm); max-width: 300px; overflow-wrap: anywhere; }
</style>
