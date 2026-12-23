<!-- Real-space panel: layer select (grouped), display popover (cmap, range, auto), point / ROI mode, ROI inputs,
     the map with the selection drawn on it, progress (layer download, virtual image), colorbar and readout. -->
<script lang="ts">
  import { onMount } from "svelte";
  import type { OverlayFn } from "../lib/contracts";
  import { VIRTUAL_LIVE, type Viewer } from "../state.svelte";
  import { CMAPS } from "../lib/gl/colormaps";
  import Colorbar from "../lib/gl/Colorbar.svelte";
  import ImageView from "../lib/gl/ImageView.svelte";
  import { drawLine, drawMask, drawRoiDrag, drawScaleBar, drawSelection, OVERLAY_COLORS } from "../lib/overlay/draw";
  import { fmt } from "../lib/units";
  import Icon from "../lib/ui/Icon.svelte";
  import NumberField from "../lib/ui/NumberField.svelte";
  import Panel from "../lib/ui/Panel.svelte";
  import Popover from "../lib/ui/Popover.svelte";
  import ProgressBar from "../lib/ui/ProgressBar.svelte";
  import Segmented from "../lib/ui/Segmented.svelte";
  import Select, { type SelectGroup } from "../lib/ui/Select.svelte";
  import Toggle from "../lib/ui/Toggle.svelte";
  import ToolGroup from "../lib/ui/ToolGroup.svelte";
  import Toolbar from "../lib/ui/Toolbar.svelte";
  import Contrast from "./Contrast.svelte";
  import ExportMenu from "./ExportMenu.svelte";

  let { v }: { v: Viewer } = $props();

  let view: ImageView;
  onMount(() => {
    v.views.map = view;
    return () => { if (v.views.map === view) delete v.views.map; };
  });

  const cmapOptions = CMAPS.map((c) => ({ value: c, label: c }));

  // layers grouped by layer group (first-seen order); the virtual image being computed is selectable too
  const layerGroups = $derived.by((): SelectGroup[] => {
    const out: SelectGroup[] = [], by = new Map<string, SelectGroup>();
    const group = (label: string) => {
      let g = by.get(label);
      if (!g) { g = { label, options: [] }; by.set(label, g); out.push(g); }
      return g;
    };
    for (const l of v.layerList) group(l.group).options.push({ value: l.id, label: l.name, title: l.id });
    if (v.virt || v.live) group("virtual").options.push({ value: VIRTUAL_LIVE, title: "the current virtual detector (keep it to make it a map of its own)",
      label: v.vdProgress != null ? `computing… ${v.vdProgress} %` : `${v.live?.name ?? "virtual image"} *` });
    return out;
  });
  let displayOpen = $state(false);
  const noLayers = $derived(!layerGroups.length);
  const d = $derived(v.mapLayer ? v.disp[v.mapLayer] : undefined);
  const busy = $derived(v.vdProgress != null ? v.vdProgress : v.loadingLayer ? 40 : null);

  const overlay = $derived.by((): OverlayFn => {
    const sel = v.sel, locked = v.locked, drag = v.roiDrag, bars = v.m.bars, axis = v.m.fft ? v.m.specAxis : null;
    const step = v.calib?.scan_step ?? 0, unit = v.calib?.scan_unit ?? "", pick = v.pick, shape = v.ds?.shape;
    const line = v.m.profile === "map" ? v.m.line.map : null, width = v.m.width;
    if (axis) return (c, vi) => { if (bars) drawScaleBar(c, vi, axis.per, axis.unit); };
    return (c, vi) => {
      if (pick && shape) drawMask(c, vi, pick.on, shape, { 1: OVERLAY_COLORS.picked });
      if (drag) {
        const { a, b } = drag;
        drawRoiDrag(c, vi, { y0: Math.min(a.y, b.y), x0: Math.min(a.x, b.x), y1: Math.max(a.y, b.y) + 1, x1: Math.max(a.x, b.x) + 1 });
      }
      drawSelection(c, vi, sel, { locked, roi: false });
      if (line) drawLine(c, vi, line, width);
      if (bars) drawScaleBar(c, vi, step, unit);
    };
  });
  const cursor = $derived(v.mode === "roi" ? (v.roiFixed ? "move" : "crosshair") : "crosshair");
</script>

<Panel label="real space">
  <Toolbar label="map">
    {#if noLayers}
      <Select label="map" value="" options={[{ value: "", label: "no maps yet", disabled: true }]} disabled
              title="this dataset has no maps: compute a virtual image" />
    {:else}
      <Select label="map" value={v.layerId ?? ""} groups={layerGroups} maxWidth="260px"
              onchange={(id) => { void v.selectLayer(id); }} />
      {#if v.layerMeta?.group === "virtual"}
        <button type="button" class="ghost icon" aria-label="remove this virtual image" title="remove this virtual image" disabled={v.status.state !== "live"}
                onclick={() => v.dropLayer(v.layerMeta!.id)}><Icon name="close" /></button>
      {/if}
    {/if}
    <Popover title="colormap and display range" heading="map display" class="shrink" bind:open={displayOpen}>
      {#snippet trigger()}<span class="ell">{v.m.fft ? "spectrum: log" : d ? `${d.cmap} · ${fmt(d.vmin)}…${fmt(d.vmax)}` : "display"}</span>{/snippet}
      {#if v.m.fft}<span class="muted">settings of the map; its spectrum has its own</span>{/if}
      {#if d && displayOpen && v.m.mapHist}
        <Contrast hist={v.m.mapHist} lo={d.vmin} hi={d.vmax} label="histogram of the map" onauto={() => v.autoRange()}
                  onlimits={(vmin, vmax, done) => v.setLayerDisp({ vmin, vmax }, done)} />
      {/if}
      {#if d}
        <Select label="cmap" value={d.cmap} options={cmapOptions} onchange={(c) => v.setLayerDisp({ cmap: c })} />
        <div class="row">
          <NumberField label="min" value={+d.vmin.toPrecision(4)} width="84px" title="lower display limit"
                       onchange={(x) => v.setLayerDisp({ vmin: x })} />
          <NumberField label="max" value={+d.vmax.toPrecision(4)} width="84px" title="upper display limit"
                       onchange={(x) => v.setLayerDisp({ vmax: x })} />
          <button type="button" title="auto contrast: the server's 0.5–99.5 % range (symmetric layers: ± max)"
                  onclick={() => v.autoRange()}>auto</button>
        </div>
      {:else}
        <span class="muted">no map shown</span>
      {/if}
    </Popover>
    <ExportMenu {v} target="map" {overlay} visibleRect={() => view?.visibleRect() ?? null} />
  </Toolbar>
  <Toolbar label="selection">
    <Segmented label="selection mode" value={v.mode} onchange={(m) => v.setMode(m)} options={[
      { value: "point", label: "point", title: "hover = live DP, click = lock / unlock" },
      { value: "roi", label: "ROI", title: "drag a rectangle = summed DP" },
      { value: "range", label: "range", title: "every position whose value on this map lies within limits = their summed DP" }]} />
    <span class="spacer"></span>
    <button type="button" class="ghost" aria-pressed={v.m.fft} title="spectrum (FFT) of the map: periods in the image; hover reads frequency and period"
            onclick={() => { v.m.fft = !v.m.fft; }}>FFT</button>
  </Toolbar>
  {#if v.mode === "roi"}
    <Toolbar label="ROI">
      <ToolGroup label="ROI">
        <NumberField label="y0" value={v.roi.y0} step={1} min={0} width="56px" onchange={(x) => { v.roi.y0 = x; v.roiFromInputs(); }}
                     title="top row (grid coordinates, as in the readout)" />
        <NumberField label="x0" value={v.roi.x0} step={1} min={0} width="56px" onchange={(x) => { v.roi.x0 = x; v.roiFromInputs(); }}
                     title="left column" />
        <NumberField label="h" value={v.roi.h} step={1} min={1} width="56px" onchange={(x) => { v.roi.h = x; v.roiFromInputs(); }}
                     title="height in scan pixels" />
        <NumberField label="w" value={v.roi.w} step={1} min={1} width="56px" onchange={(x) => { v.roi.w = x; v.roiFromInputs(); }}
                     title="width in scan pixels" />
      </ToolGroup>
      <Toggle label="fixed size" checked={v.roiFixed} onchange={(on) => v.setRoiFixed(on)}
              title="keep h × w: hover = ROI follows the cursor (live summed DP), click = lock / unlock, drag = move; arrows move (Shift ×10)" />
    </Toolbar>
  {/if}
  {#if v.mode === "range" && v.pick && v.m.mapHist}
    <Toolbar label="range of values" class="wrap">
      <Contrast hist={v.m.mapHist} lo={v.pick.lo} hi={v.pick.hi} label="histogram of the map with the range" onlimits={(lo, hi) => v.setPick(lo, hi)} />
      <NumberField label="from" width="84px" value={+v.pick.lo.toPrecision(4)} onchange={(x) => v.setPick(x, v.pick!.hi)} />
      <NumberField label="to" width="84px" value={+v.pick.hi.toPrecision(4)} onchange={(x) => v.setPick(v.pick!.lo, x)} />
      <span class="muted">{v.pick.n} positions</span>
    </Toolbar>
  {/if}
  <div class="image">
    <ImageView bind:this={view} image={v.m.fft ? v.m.spec : v.mapImage} display={v.m.fft ? v.m.specDisplay : v.mapDisplay} {overlay} {cursor}
               onhover={(p) => v.rsHover(p)} onclick={(p) => v.rsClick(p)} ondown={(p) => v.rsDown(p)}
               onmove={(p) => v.rsMove(p)} onup={(p) => v.rsUp(p)} oncancel={() => v.cancelDrag()} onstats={(s) => v.onStats("map", s)} />
    <ProgressBar value={busy ?? 0} active={busy != null}
                 label={v.vdProgress != null ? "virtual image" : "loading the map"} />
    {#if noLayers && v.ds}
      <div class="empty muted">no maps yet: hover here for diffraction patterns, or draw a virtual detector on the DP</div>
    {/if}
    {#if v.m.fft}<span class="tag" title="|FFT|: mean subtracted, Hann window, log scale">spectrum</span>
    {:else if v.mapLayer === VIRTUAL_LIVE && v.live?.state === "preview"}
      <span class="tag" title="computed on a coarse grid while the detector moves; the exact image follows on release">preview</span>
    {/if}
  </div>
  <div class="cbar-row">
    {#if v.mapLayer && !v.m.fft}<Colorbar display={v.mapDisplay} unit={v.mapUnit} />{/if}
  </div>
  <div class="readout">{v.rsReadout}</div>
</Panel>

<style>
  .image {
    position: relative; flex: 1; min-height: 160px; border-radius: var(--radius-sm); overflow: hidden;
    --view-bg: var(--image-bg);
  }
  .row { display: flex; align-items: center; gap: 6px; }
  .ell { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
  .cbar-row { min-height: 14px; }
  .tag {
    position: absolute; left: 8px; top: 8px; padding: 1px 6px; border-radius: var(--radius-sm); pointer-events: none;
    font-size: var(--text-xs); color: #fff; background: rgba(0, 0, 0, .6);
  }
  .empty {
    position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; padding: 24px;
    text-align: center; pointer-events: none; font-size: var(--text-sm);
  }
</style>
