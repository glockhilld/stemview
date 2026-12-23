<!-- Diffraction panel: source, inpaint, display popover (scale, cmap, min / max %); overlays (one toggle per
     overlay group, vector scale), mask, k axes, k unit; the DP with its overlay; the virtual detector toolbar
     (off / ring / disk / rect / presets, parameters in the k unit, progress, keep): the map follows it while it is
     dragged and the exact image is computed on release; hover readout. -->
<script lang="ts">
  import { onMount } from "svelte";
  import type { OverlayFn } from "../lib/contracts";
  import type { Scale } from "../lib/contracts";
  import type { KUnit } from "../lib/protocol";
  import type { Quantity, Viewer } from "../state.svelte";
  import { CMAPS } from "../lib/gl/colormaps";
  import ImageView from "../lib/gl/ImageView.svelte";
  import { drawDPOverlay } from "../lib/overlay/draw";
  import Icon from "../lib/ui/Icon.svelte";
  import NumberField from "../lib/ui/NumberField.svelte";
  import Panel from "../lib/ui/Panel.svelte";
  import Popover from "../lib/ui/Popover.svelte";
  import Segmented from "../lib/ui/Segmented.svelte";
  import Select from "../lib/ui/Select.svelte";
  import Toggle from "../lib/ui/Toggle.svelte";
  import Toolbar from "../lib/ui/Toolbar.svelte";
  import CalibBar from "./CalibBar.svelte";
  import ComMenu from "./ComMenu.svelte";
  import Contrast from "./Contrast.svelte";
  import DetectorMenu from "./DetectorMenu.svelte";
  import ExportMenu from "./ExportMenu.svelte";

  let { v }: { v: Viewer } = $props();

  let view: ImageView;
  onMount(() => {
    v.views.dp = view;
    return () => { if (v.views.dp === view) delete v.views.dp; };
  });

  const cmapOptions = CMAPS.map((c) => ({ value: c, label: c }));
  const quantities = [["sum", "sum"], ["x", "CoM x"], ["y", "CoM y"], ["magnitude", "|CoM|"], ["direction", "CoM direction"],
    ["icom", "iCoM"], ["dcom", "dCoM"]].map(([value, label]) => ({ value, label }));
  let presetsOpen = $state(false);
  let displayOpen = $state(false);
  const groupList = $derived(v.ds?.overlay_groups ?? []);
  const groupsOn = $derived(groupList.filter((g) => v.groups[g.id] !== false).length);
  const unitOptions = $derived(v.units.map((u) => ({ value: u, label: u })));

  const overlay = $derived.by((): OverlayFn => {
    const groups = { ...v.groups };
    const o = {
      sig: v.sig, centre: v.centre, prims: v.prims, vectorScale: v.vectorScale, hoverKey: v.hoverKey,
      visible: (g: string) => groups[g] !== false,
      mask: v.showMask ? v.mask : null, axes: v.showAxes ? { factor: v.k.f, unit: v.k.u } : null, det: v.quantity === "sum" ? v.whole : v.det,
      line: v.m.profile === "dp" && v.m.line.dp ? { line: v.m.line.dp, width: v.m.width } : null,
      bar: v.m.bars && v.k.u !== "px" ? { per: v.k.f, unit: v.k.u } : null,
      circle: v.cal ? { ...v.cal.circle } : null,
    };
    return (c, vi) => drawDPOverlay(c, vi, o);
  });
</script>

<Panel label="diffraction">
  <Toolbar label="diffraction source and display">
    <Select ariaLabel="DP source" title="DP source" value={v.dpSource} options={v.sources} maxWidth="190px"
            onchange={(s) => v.setSource(s)} />
    <Toggle label="inpaint" checked={v.inpaint} onchange={(on) => v.setInpaint(on)}
            disabled={!!v.ds && !v.ds.inpaint}
            title={v.ds && !v.ds.inpaint ? "this dataset has no inpainting matrix" : "inpaint masked detector pixels"} />
    <span class="spacer"></span>
    <Popover title="DP display: scale, colormap, contrast" heading="DP display" align="end" class="shrink" bind:open={displayOpen}>
      {#snippet trigger()}<span class="ell">{#if v.m.diffDisplay}A − B · ±{+v.m.diffDisplay.vmax.toPrecision(3)}{:else}{v.dpScale} · {v.dpCmap} · {v.dpFixed ? "fixed" : `${v.minPct}–${v.maxPct} %`}{/if}</span>{/snippet}
      {#if v.m.diffDisplay}<span class="muted">settings of A and B; the difference has its own: linear, symmetric about 0</span>{/if}
      {#if displayOpen && v.m.shown && !v.m.diffDisplay}
        <Contrast hist={v.m.shown.hist} lo={v.dpDisplay.vmin} hi={v.dpDisplay.vmax} label="histogram of the pattern"
                  onlimits={(vmin, vmax, done) => v.setDpDisplay({ fixed: { vmin, vmax } }, done)} onauto={() => v.setDpDisplay({ fixed: null })} />
        {#if v.dpFixed}<button type="button" class="ghost" onclick={() => v.setDpDisplay({ fixed: null })}>same limits for every pattern · back to percentiles</button>{/if}
      {/if}
      <Segmented label="scale" value={v.dpScale} onchange={(s: Scale) => v.setDpDisplay({ scale: s })} options={[
        { value: "log", label: "log" }, { value: "sqrt", label: "sqrt" }, { value: "linear", label: "linear" }]} />
      <Select label="cmap" value={v.dpCmap} options={cmapOptions} onchange={(c) => v.setDpDisplay({ cmap: c })} />
      <div class="row">
        <NumberField label="min" suffix="%" value={v.minPct} min={0} max={99} step={1}
                     title="lower display limit, percentile of all pixels (zeros included): 0 for single frames, ~50 lifts the diffuse background of sums"
                     onchange={(x) => v.setDpDisplay({ minPct: x })} />
        <NumberField label="max" suffix="%" value={v.maxPct} min={50} max={100} step={0.1}
                     title="upper display limit, percentile of non-zero pixels"
                     onchange={(x) => v.setDpDisplay({ maxPct: x })} />
      </div>
    </Popover>
    <ExportMenu {v} target="dp" {overlay} scale={2} visibleRect={() => view?.visibleRect() ?? null} />
  </Toolbar>
  <Toolbar label="overlays">
    <Popover label={groupList.length ? `overlays ${groupsOn}/${groupList.length}` : "overlays"} heading="overlay groups"
             title="overlay groups of the dataset's analysis; vector scale">
      {#each groupList as g (g.id)}
        <Toggle label={g.id} checked={v.groups[g.id] !== false} onchange={(on) => v.setGroup(g.id, on)} />
      {:else}
        <span class="muted">no overlay groups</span>
      {/each}
      <Toggle label="k axes" checked={v.showAxes} onchange={(on) => { v.showAxes = on; }}
              title="k axes through the DP centre (kx → right, ky → down, detector frame)" />
      <Toggle label="scale bars" checked={v.m.bars} onchange={(on) => { v.m.bars = on; }} title="on both views and in exported pictures, where the scale is known" />
      <NumberField label="vectors ×" value={v.vectorScale} min={0} step={1}
                   title="vectors (arrows) are drawn magnified by this factor; 0 hides them"
                   onchange={(x) => { v.vectorScale = Math.max(0, x); }} />
    </Popover>
    <Toggle label="mask" checked={v.showMask} onchange={(on) => { v.showMask = on; }}
            title="masked detector pixels: inpainted (red), beam stop (blue)" />
    <span class="spacer"></span>
    <Select ariaLabel="k unit" value={v.kUnit} options={unitOptions} onchange={(u) => v.setKUnit(u as KUnit)}
            title="unit for k: readout, axes, detector parameters and k values in the info tables" />
    <button type="button" class="ghost icon" aria-label="calibrate" aria-pressed={v.cal != null} onclick={() => v.openCalib(!v.cal)}
            title="calibrate: put a circle on the bright-field disk (centre, detector pixel size), voltage, scan step"><Icon name="target" /></button>
  </Toolbar>
  {#if v.cal}<CalibBar {v} cal={v.cal} />{/if}
  <div class="image">
    <ImageView bind:this={view} image={v.m.shown?.image ?? null} display={v.dpDisplay} {overlay} largest={!v.m.diffDisplay}
               cursor={v.cal ? "move" : v.m.profile === "dp" ? "crosshair" : v.tool === "none" ? "crosshair" : "cell"}
               onhover={(p) => v.dpHover(p)} ondown={(p) => v.vdDown(p)} onmove={(p) => v.vdMove(p)}
               onup={(p) => v.vdUp(p)} onclick={() => v.vdUp(null)} oncancel={() => v.cancelDrag()} onstats={(s) => v.onStats("dp", s)} />
  </div>
  <Toolbar label="virtual detector">
    <Segmented label="virtual detector" value={v.tool.startsWith("preset:") ? "preset" : v.tool}
               onchange={(t) => v.setTool(t === "preset" ? "preset:0" : t)} options={[
      { value: "none", label: "off", title: "no virtual detector" },
      { value: "ring", label: "ring", title: "ring around the DP centre; drag radially, the map follows" },
      { value: "disk", label: "disk", title: "drag from the centre outwards" },
      { value: "rect", label: "rect", title: "drag corners" },
      ...(v.presets.length ? [{ value: "preset", label: v.preset?.name ?? v.presets[0].name,
                                title: "ready-made detector: of the dataset's analysis, or from the bright-field disk" }] : [])]} />
    {#if v.presets.length > 1}
      <Popover ariaLabel="detector presets" title="ready-made detectors: of the dataset's analysis, and from the bright-field disk" heading="presets" class="ghost icon"
               bind:open={presetsOpen}>
        {#each v.presets as p, i (i)}
          <button type="button" class:ghost={v.tool !== `preset:${i}`} title={v.presetText(i)}
                  onclick={() => { v.setTool(`preset:${i}`); presetsOpen = false; }}>{p.name}</button>
        {/each}
      </Popover>
    {/if}
    {#if v.tool !== "none" && v.quantity === "sum"}<DetectorMenu {v} />{/if}
  </Toolbar>
  <Toolbar label="quantity">
    <Select ariaLabel="quantity" title="what is computed from the detector's pixels: their sum, or the centre of mass of the pattern in them (without a detector: in a little more than the bright-field disk)"
            value={v.quantity} options={quantities} onchange={(q) => v.setQuantity(q as Quantity)} />
    {#if v.quantity !== "sum"}<ComMenu {v} />{/if}
    <span class="grow muted" title={v.vdLine}>{v.vdText}</span>
    {#if v.vdBadge && v.vdBadge !== "done"}<span class="badge mono" class:bad={v.vdBadge === "failed"} title={v.vdLine}>{v.vdBadge}</span>{/if}
    {#if v.virt}
      <button type="button" class="ghost icon" aria-label="cancel the virtual image" title="cancel"
              onclick={() => v.cancelVirtual()}><Icon name="close" /></button>
    {/if}
    <button type="button" class="primary" disabled={!v.canKeep}
            title="keep this virtual image as a map of its own (otherwise the next detector replaces it)"
            onclick={() => v.keep()}>keep</button>
  </Toolbar>
  <div class="readout" class:vd={!v.dpReadout}>{v.dpReadout || v.vdLine}</div>
</Panel>

<style>
  .image {
    position: relative; flex: 1; min-height: 160px; border-radius: var(--radius-sm); overflow: hidden;
    --view-bg: var(--image-bg);
  }
  .row { display: flex; align-items: center; gap: 6px; }
  .readout.vd { color: var(--fg-muted); opacity: .85; }
  .badge { color: var(--fg-muted); font-size: var(--text-xs); }
  .badge.bad { color: var(--bad); }
  .ell { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
</style>
