<!-- UI demo: the three-column layout with every lib/ui component, fake info tables, and plain 2D canvases that
     draw overlays with lib/overlay/draw.ts (key hover DP <-> table both ways). Toolbars mirror the M2 controls. -->
<script lang="ts">
  import { onMount } from "svelte";
  import type { PointerPos, ViewInfo } from "../src/lib/contracts";
  import type { Detector, Key, KUnit, Rect } from "../src/lib/protocol";
  import { drawDPOverlay, drawRoiDrag, drawSelection, keyAt, sameKey, withDetectorDefaults } from "../src/lib/overlay/draw";
  import { availableUnits, defaultUnit, detectorText, fmt, kfmt, resolveK } from "../src/lib/units";
  import HelpPanel from "../src/lib/ui/HelpPanel.svelte";
  import Icon from "../src/lib/ui/Icon.svelte";
  import InfoTables from "../src/lib/ui/InfoTables.svelte";
  import Layout from "../src/lib/ui/Layout.svelte";
  import NumberField from "../src/lib/ui/NumberField.svelte";
  import Panel from "../src/lib/ui/Panel.svelte";
  import PerfPanel from "../src/lib/ui/PerfPanel.svelte";
  import Popover from "../src/lib/ui/Popover.svelte";
  import ProgressBar from "../src/lib/ui/ProgressBar.svelte";
  import Segmented from "../src/lib/ui/Segmented.svelte";
  import Select from "../src/lib/ui/Select.svelte";
  import StatusPill, { type PillState } from "../src/lib/ui/StatusPill.svelte";
  import ThemeToggle from "../src/lib/ui/ThemeToggle.svelte";
  import Toggle from "../src/lib/ui/Toggle.svelte";
  import ToolGroup from "../src/lib/ui/ToolGroup.svelte";
  import Toolbar from "../src/lib/ui/Toolbar.svelte";
  import { install, register } from "../src/lib/ui/shortcuts";
  import { toggleTheme } from "../src/lib/ui/theme";
  import CanvasView from "./CanvasView.svelte";
  import {
    bitmap, CALIB, CMAPS, dpImage, fakePerf, GRID, GRID0, gradientCss, mapImage, mask, OVERLAY_GROUPS, percentile,
    PRESETS, PRIMS, SIG, TABLES,
  } from "./fake";

  const cmapOptions = CMAPS.map((c) => ({ value: c, label: c }));

  // ------------------------------------------------------------------ header
  let dataset = $state("tilt_series");
  let pill = $state<PillState>("live");
  const pillMessage = $derived(pill === "mismatch" ? "protocol mismatch: server 2, client 1"
    : pill === "error" ? "dataset 'x' not found" : undefined);
  let helpOpen = $state(false);
  let perfOpen = $state(false);
  const perf = fakePerf();

  // ------------------------------------------------------------------ real space
  const map = mapImage(), [NY, NX] = GRID;
  const layerGroups = [
    { label: "strain", options: [{ value: "exx", label: "εxx" }, { value: "eyy", label: "εyy" }, { value: "exy", label: "εxy" }, { value: "rot", label: "rotation" }] },
    { label: "fit", options: [{ value: "resid", label: "fit residual" }, { value: "nspots", label: "spots used" }] },
    { label: "virtual", options: [{ value: "virtual_1", label: "HAADF ring 23–28 mrad" }] },
  ];
  let layer = $state("exx");
  let rsCmap = $state("RdBu_r");
  let rsMin = $state(-0.5), rsMax = $state(0.5);
  let mode = $state<"point" | "roi">("point");
  let roi = $state({ y0: 10, x0: 12, h: 16, w: 16 });
  let roiFixed = $state(false);
  let sel = $state<Rect | null>({ y0: 20, y1: 21, x0: 30, x1: 31 });
  let locked = $state(true);
  let roiDrag = $state<{ a: { y: number; x: number }; b: { y: number; x: number } } | null>(null);
  let rsReadout = $state("");
  let progress = $state<number | null>(null);
  const rsBitmap = $derived(bitmap(map, NX, NY, rsCmap, rsMin, rsMax));

  const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
  const pix = (p: PointerPos) => ({ y: Math.floor(p.y), x: Math.floor(p.x) });
  function roiAt(q: { y: number; x: number }): Rect {
    const h = clamp(roi.h, 1, NY), w = clamp(roi.w, 1, NX);
    const y0 = clamp(q.y - Math.floor(h / 2), 0, NY - h), x0 = clamp(q.x - Math.floor(w / 2), 0, NX - w);
    return { y0, x0, y1: y0 + h, x1: x0 + w };
  }
  function setSel(s: Rect) {
    sel = s;
    if (mode === "roi") roi = { y0: s.y0, x0: s.x0, h: s.y1 - s.y0, w: s.x1 - s.x0 };
  }
  function rsHover(p: PointerPos | null) {
    if (!p || !p.inside) { rsReadout = ""; return; }
    const q = pix(p), v = map[q.y * NX + q.x];
    rsReadout = `(y ${q.y}, x ${q.x})  pose0 scan (${q.y + GRID0[0]}, ${q.x + GRID0[2]})   εxx: ${fmt(v)} %`;
    if (mode === "point" && !locked) setSel({ y0: q.y, x0: q.x, y1: q.y + 1, x1: q.x + 1 });
    if (mode === "roi" && roiFixed && !locked) setSel(roiAt(q));
  }
  function rsClick(p: PointerPos) {
    if (!p.inside) return;
    const q = pix(p);
    if (mode === "roi" && roiFixed) {
      const s = sel;
      if (locked && s && q.y >= s.y0 && q.y < s.y1 && q.x >= s.x0 && q.x < s.x1) { locked = false; return; }
      locked = true; setSel(roiAt(q)); return;
    }
    if (mode !== "point") return;
    if (locked && sel && sel.y0 === q.y && sel.x0 === q.x) { locked = false; return; }
    locked = true; setSel({ y0: q.y, x0: q.x, y1: q.y + 1, x1: q.x + 1 });
  }
  function rsDown(p: PointerPos) { if (mode === "roi" && !roiFixed) roiDrag = { a: pix(p), b: pix(p) }; }
  function rsMove(p: PointerPos) {
    if (mode !== "roi") return;
    if (roiFixed) { locked = true; setSel(roiAt(pix(p))); } else if (roiDrag) roiDrag = { ...roiDrag, b: pix(p) };
  }
  function rsUp(p: PointerPos) {
    if (!roiDrag) return;
    const a = roiDrag.a, b = pix(p);
    roiDrag = null; locked = true;
    setSel({ y0: clamp(Math.min(a.y, b.y), 0, NY - 1), x0: clamp(Math.min(a.x, b.x), 0, NX - 1),
             y1: clamp(Math.max(a.y, b.y) + 1, 1, NY), x1: clamp(Math.max(a.x, b.x) + 1, 1, NX) });
  }
  function roiFromInputs() {
    const h = clamp(Math.round(roi.h) || 1, 1, NY), w = clamp(Math.round(roi.w) || 1, 1, NX);
    const y0 = clamp(Math.round(roi.y0) || 0, 0, NY - h), x0 = clamp(Math.round(roi.x0) || 0, 0, NX - w);
    locked = true; setSel({ y0, x0, y1: y0 + h, x1: x0 + w });
  }
  function move(dy: number, dx: number) {
    if (!sel) return;
    const h = sel.y1 - sel.y0, w = sel.x1 - sel.x0;
    const y0 = clamp(sel.y0 + dy, 0, NY - h), x0 = clamp(sel.x0 + dx, 0, NX - w);
    locked = true; setSel({ y0, x0, y1: y0 + h, x1: x0 + w });
  }
  function auto() {
    const a = Math.max(Math.abs(percentile(map, 0.5)), Math.abs(percentile(map, 99.5)));
    rsMin = +(-a).toPrecision(4); rsMax = +a.toPrecision(4);
  }
  function rsOverlay(c: CanvasRenderingContext2D, v: ViewInfo) {
    if (roiDrag) {
      const { a, b } = roiDrag;
      drawRoiDrag(c, v, { y0: Math.min(a.y, b.y), x0: Math.min(a.x, b.x), y1: Math.max(a.y, b.y) + 1, x1: Math.max(a.x, b.x) + 1 });
    }
    drawSelection(c, v, sel, { locked, roi: mode === "roi" });
  }
  const rsVersion = $derived(JSON.stringify([sel, locked, roiDrag, mode]));

  function compute() {
    progress = 0;
    const t0 = performance.now();
    const tick = () => {
      progress = Math.min(100, (performance.now() - t0) / 20);
      if (progress < 100) requestAnimationFrame(tick);
      else { vdProg = `done in ${((performance.now() - t0) / 1000).toFixed(1)} s`; setTimeout(() => { progress = null; }, 300); }
      if (progress < 100) vdProg = `${Math.round(progress)} %`;
    };
    requestAnimationFrame(tick);
  }

  // ------------------------------------------------------------------ diffraction
  const dp = dpImage(), maskCodes = mask(), [SY, SX] = SIG;
  let source = $state("all");
  let inpaint = $state(true);
  let dpScale = $state<"log" | "sqrt" | "linear">("log");
  let dpCmap = $state("inferno");
  let minPct = $state(50), maxPct = $state(99.8);
  const dpBitmap = $derived.by(() => {
    const hi = percentile(dp.filter((x) => x > 0), maxPct), lo = percentile(dp, minPct);
    return bitmap(dp, SX, SY, dpCmap, Math.min(lo, hi * 0.5), Math.max(hi, 1e-6), dpScale);
  });
  let groups = $state<Record<string, boolean>>(Object.fromEntries(OVERLAY_GROUPS.map((g) => [g.id, g.visible])));
  let vectorScale = $state(10);
  let showMask = $state(false);
  let showAxes = $state(true);
  const units = availableUnits(CALIB);
  let kUnit = $state<KUnit>(defaultUnit(CALIB, null));
  let hoverKey = $state<Key | null>(null);
  let dpReadout = $state("");
  const visible = (g: string) => groups[g] !== false;
  const nGroupsOn = $derived(OVERLAY_GROUPS.filter((g) => groups[g.id]).length);

  let tool = $state<string>("preset:0");
  const preset = $derived(tool.startsWith("preset:") ? PRESETS[+tool.slice(7)] : null);
  const det = $derived.by((): Detector | null => {
    if (preset) return withDetectorDefaults(preset.det, CALIB.centre);
    const [cy, cx] = CALIB.centre, m = Math.min(SY, SX);
    if (tool === "ring") return { kind: "ring", cy, cx, r0: Math.round((m * 5) / 32), r1: Math.round((m * 55) / 256) };
    if (tool === "disk") return { kind: "disk", cy: cy + 21, cx: cx + 12, r1: 6.5 };
    if (tool === "rect") return { kind: "rect", y0: 18, y1: 40, x0: 80, x1: 112 };
    return null;
  });
  // the presets trigger shows the preset name; M2 printed "name: parameters"
  const detText = $derived(det ? detectorText(det, CALIB, kUnit) : "");
  let vdProg = $state("");

  function dpOverlay(c: CanvasRenderingContext2D, v: ViewInfo) {
    const K = resolveK(CALIB, kUnit);
    drawDPOverlay(c, v, {
      sig: SIG, centre: CALIB.centre, prims: PRIMS, visible, vectorScale, hoverKey,
      mask: showMask ? maskCodes : null, axes: showAxes ? { factor: K.f, unit: K.u } : null, det,
    });
  }
  const dpVersion = $derived(JSON.stringify([hoverKey, groups, vectorScale, showMask, showAxes, kUnit, det]));

  function keyLabel(key: Key): string {
    for (const t of TABLES)
      if (t.kind === "table" && t.key_label && t.rows.some((r) => sameKey(r.key, key))) return t.key_label;
    return "key";
  }
  function dpHover(p: PointerPos | null, v: ViewInfo) {
    if (!p || !p.inside) { dpReadout = ""; hoverKey = null; return; }
    const q = pix(p), val = dp[q.y * SX + q.x], [cy, cx] = CALIB.centre, K = resolveK(CALIB, kUnit);
    const kx = (p.x - 0.5 - cx) * K.f, ky = (p.y - 0.5 - cy) * K.f;
    const kr = Math.hypot(kx, ky), phi = (Math.atan2(ky, kx) * 180) / Math.PI;
    let s = `k (${kfmt(kx, K.d)}, ${kfmt(ky, K.d)}) ${K.u}  |k| ${kr.toFixed(K.d)} ${K.u}  φ ${phi.toFixed(0)}°  ` +
      `det (${q.y}, ${q.x})  I ${fmt(val)}`;
    const key = keyAt(PRIMS, p, v, visible);
    if (key != null) s += `   ${keyLabel(key)} ${key}`;
    dpReadout = s;
    hoverKey = key;
  }

  // ------------------------------------------------------------------ info
  const posInfo = $derived.by(() => {
    if (!sel) return ["hover the map", ""];
    const area = (sel.y1 - sel.y0) * (sel.x1 - sel.x0);
    const where = area === 1 ? `grid (y ${sel.y0}, x ${sel.x0}) · pose0 scan (${sel.y0 + GRID0[0]}, ${sel.x0 + GRID0[2]})`
      : `ROI y ${sel.y0}–${sel.y1 - 1}, x ${sel.x0}–${sel.x1 - 1} (${area} px)`;
    return [where, `${area * 5} frames · ${Math.round(area * 5 * 21733.4)} counts · 12 ms`];
  });

  // ------------------------------------------------------------------ shortcuts
  onMount(() => {
    const arrows: [string, number, number, string][] = [
      ["ArrowUp", -1, 0, "up"], ["ArrowDown", 1, 0, "down"], ["ArrowLeft", 0, -1, "left"], ["ArrowRight", 0, 1, "right"]];
    const off = register([
      ...arrows.map(([k, dy, dx, name]) => ({
        id: `move.${name}`, keys: [k], description: `move the locked pixel / ROI ${name}`, group: "selection",
        run: () => move(dy, dx), when: () => sel != null,
      })),
      ...arrows.map(([k, dy, dx, name]) => ({
        id: `move10.${name}`, keys: [`Shift+${k}`], description: `move ${name} by 10`, group: "selection",
        run: () => move(10 * dy, 10 * dx), when: () => sel != null,
      })),
      { id: "unlock", keys: ["Escape"], description: "unlock (hover follows the pointer again)", group: "selection",
        run: () => { locked = false; } },
      { id: "mode", keys: ["r"], description: "point / ROI mode", group: "selection",
        run: () => { mode = mode === "point" ? "roi" : "point"; } },
      { id: "axes", keys: ["k"], description: "k axes on / off", group: "diffraction", run: () => { showAxes = !showAxes; } },
      { id: "mask", keys: ["m"], description: "mask on / off", group: "diffraction", run: () => { showMask = !showMask; } },
      { id: "help", keys: ["?"], description: "this help", group: "general", run: () => { helpOpen = !helpOpen; } },
      { id: "perf", keys: ["p"], description: "performance panel", group: "general", run: () => { perfOpen = !perfOpen; } },
      { id: "theme", keys: ["t"], description: "dark / light theme", group: "general", run: () => { toggleTheme(); } },
    ]);
    const uninstall = install();
    return () => { off(); uninstall(); perf.stop(); };
  });
</script>

<Layout storageKey="stemview.demo.layout">
  {#snippet header()}
    <span class="brand">stemview</span>
    <Select ariaLabel="dataset" bind:value={dataset} maxWidth="300px" options={[
      { value: "tilt_series", label: "Tilt series · 5 poses merged" },
      { value: "scan1", label: "Single scan" },
    ]} />
    <span class="ds-info muted">scan {NY}×{NX} · 5 pose(s) · {CALIB.k_per_px} {CALIB.k_unit}/px · {CALIB.ht_kv} kV · centre ({CALIB.centre.map((v) => v.toFixed(1)).join(", ")})</span>
    <span class="spacer"></span>
    <StatusPill state={pill} message={pillMessage} server={{ version: "0.3.0", protocol: 1 }} />
    <Popover ariaLabel="demo controls" chevron={false} class="ghost icon" align="end" heading="demo">
      {#snippet trigger()}<Icon name="sliders" />{/snippet}
      <Select label="status" value={pill} onchange={(v) => { pill = v as PillState; }} options={[
        "connecting", "live", "retrying", "mismatch", "error", "closed"].map((s) => ({ value: s, label: s }))} />
      <button type="button" onclick={compute}>run a fake virtual image</button>
    </Popover>
    <button type="button" class="ghost icon" aria-label="performance panel" title="performance (p)"
            aria-pressed={perfOpen} onclick={() => { perfOpen = !perfOpen; }}><Icon name="gauge" /></button>
    <button type="button" class="ghost icon" aria-label="help" title="help (?)"
            onclick={() => { helpOpen = !helpOpen; }}><Icon name="help" /></button>
    <ThemeToggle />
  {/snippet}

  {#snippet left()}
    <Panel label="real space">
      <Toolbar label="map">
        <Select label="map" bind:value={layer} groups={layerGroups} maxWidth="170px" />
        <Popover label="{rsCmap} · {fmt(rsMin)}…{fmt(rsMax)}" title="display range and colormap" heading="display">
          <Select label="cmap" bind:value={rsCmap} options={cmapOptions} />
          <div class="row">
            <NumberField label="min" bind:value={rsMin} width="76px" />
            <NumberField label="max" bind:value={rsMax} width="76px" />
            <button type="button" title="auto contrast (0.5–99.5 %)" onclick={auto}>auto</button>
          </div>
        </Popover>
        <span class="spacer"></span>
        <Segmented label="selection mode" bind:value={mode} options={[
          { value: "point", label: "point", title: "hover = live DP, click = lock / unlock" },
          { value: "roi", label: "ROI", title: "drag a rectangle = summed DP" }]} />
      </Toolbar>
      {#if mode === "roi"}
        <Toolbar label="ROI">
          <ToolGroup label="ROI">
            <NumberField label="y0" bind:value={roi.y0} step={1} min={0} width="52px" onchange={roiFromInputs}
                         title="top row (grid coordinates, as in the readout)" />
            <NumberField label="x0" bind:value={roi.x0} step={1} min={0} width="52px" onchange={roiFromInputs} title="left column" />
            <NumberField label="h" bind:value={roi.h} step={1} min={1} width="52px" onchange={roiFromInputs} title="height in scan pixels" />
            <NumberField label="w" bind:value={roi.w} step={1} min={1} width="52px" onchange={roiFromInputs} title="width in scan pixels" />
          </ToolGroup>
          <Toggle label="fixed size" bind:checked={roiFixed}
                  title="keep h × w: hover = ROI follows the cursor, click = lock / unlock, drag = move; arrows move (Shift ×10)" />
        </Toolbar>
      {/if}
      <div class="image">
        <CanvasView label="map" image={rsBitmap} width={NX} height={NY} overlay={rsOverlay} version={rsVersion}
                    onhover={rsHover} onclick={rsClick} ondown={rsDown} onmove={rsMove} onup={rsUp} />
        <ProgressBar value={progress ?? 0} active={progress != null} label="virtual image" />
      </div>
      <div class="cbar">
        <span class="mono">{fmt(rsMin)} %</span>
        <span class="grad" style:background={gradientCss(rsCmap)}></span>
        <span class="mono">{fmt(rsMax)} %</span>
      </div>
      <div class="readout">{rsReadout}</div>
    </Panel>
  {/snippet}

  {#snippet centre()}
    <Panel label="diffraction">
      <Toolbar label="diffraction source and display">
        <Select ariaLabel="DP source" bind:value={source} maxWidth="170px" options={[
          { value: "all", label: "sum of 5 poses (aligned)" },
          ...[0, 1, 2, 3, 4].map((k) => ({ value: `p${k}`, label: `pose ${k} only` })),
          { value: "pacbed", label: "PACBED (whole scan)" }]} />
        <Toggle label="inpaint" bind:checked={inpaint} />
        <span class="spacer"></span>
        <Popover label="{dpScale} · {dpCmap}" title="DP display" heading="DP display" align="end">
          <Segmented label="scale" bind:value={dpScale} options={[
            { value: "log", label: "log" }, { value: "sqrt", label: "sqrt" }, { value: "linear", label: "linear" }]} />
          <Select label="cmap" bind:value={dpCmap} options={cmapOptions} />
          <div class="row">
            <NumberField label="min" suffix="%" bind:value={minPct} min={0} max={99} step={1}
                         title="lower display limit, percentile of all pixels (zeros included)" />
            <NumberField label="max" suffix="%" bind:value={maxPct} min={50} max={100} step={0.1}
                         title="upper display limit, percentile of nonzero pixels" />
          </div>
        </Popover>
      </Toolbar>
      <Toolbar label="overlays">
        <Popover label="overlays {nGroupsOn}/{OVERLAY_GROUPS.length}" heading="overlay groups">
          {#each OVERLAY_GROUPS as g (g.id)}
            <Toggle label={g.id} bind:checked={groups[g.id]} />
          {/each}
          <NumberField label="vectors ×" bind:value={vectorScale} min={0} step={1}
                       title="vectors (arrows) are drawn magnified by this factor; 0 hides them" />
        </Popover>
        <Toggle label="mask" bind:checked={showMask} />
        <Toggle label="k axes" bind:checked={showAxes} title="k axes through the DP centre (kx → right, ky → down)" />
        <span class="spacer"></span>
        <Select label="k in" value={kUnit} onchange={(v) => { kUnit = v as KUnit; }} options={units.map((u) => ({ value: u, label: u }))}
                title="unit for k: readout, axes, detector parameters and k values in the info tables" />
      </Toolbar>
      <div class="image">
        <CanvasView label="diffraction pattern" image={dpBitmap} width={SX} height={SY} overlay={dpOverlay}
                    version={dpVersion} cursor={tool === "none" ? "crosshair" : "cell"} onhover={dpHover} />
      </div>
      <Toolbar label="virtual detector">
        <Segmented label="virtual detector" bind:value={tool} options={[
          { value: "none", label: "off" }, { value: "ring", label: "ring", title: "ring around the DP centre; drag radially" },
          { value: "disk", label: "disk", title: "drag from centre outwards" }, { value: "rect", label: "rect", title: "drag corners" }]} />
        <Popover label={preset ? preset.name : "presets"} title="detectors of the dataset's analysis" heading="presets">
          {#each PRESETS as p, i (p.name)}
            <button type="button" class:ghost={tool !== `preset:${i}`} title={detectorText(withDetectorDefaults(p.det, CALIB.centre), CALIB, kUnit)}
                    onclick={() => { tool = `preset:${i}`; }}>{p.name}</button>
          {/each}
        </Popover>
        <span class="grow muted" title={detText}>{detText || (tool !== "none" ? "drag on the DP" : "")}</span>
        <span class="shrink muted mono" title={vdProg}>{vdProg}</span>
        <button type="button" class="primary" disabled={!det} onclick={compute}>compute image</button>
      </Toolbar>
      <div class="readout">{dpReadout}</div>
    </Panel>
  {/snippet}

  {#snippet right()}
    <Panel label="info" scroll>
      <h3 class="section-title">position</h3>
      <div class="pos mono">
        {posInfo[0]}<br>{posInfo[1]}{#if locked && sel}{" · "}<span class="hi">locked</span>{/if}
      </div>
      <InfoTables tables={TABLES} calib={CALIB} {kUnit} {hoverKey} onhoverkey={(k) => { hoverKey = k; }} />
    </Panel>
  {/snippet}
</Layout>

<HelpPanel bind:open={helpOpen} />
{#if perfOpen}<PerfPanel {perf} floating onclose={() => { perfOpen = false; }} />{/if}

<style>
  .brand { font-weight: 700; letter-spacing: .02em; color: var(--brand); flex: none; }
  .ds-info { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: var(--text-sm); }
  .spacer { flex: 1; }
  .image { position: relative; flex: 1; min-height: 160px; border-radius: var(--radius-sm); background: var(--image-bg); overflow: hidden; }
  .row { display: flex; align-items: center; gap: 6px; }
  .cbar { display: flex; align-items: center; gap: 6px; font-size: var(--text-xs); color: var(--fg-muted); }
  .grad { width: 200px; height: 8px; border-radius: 2px; border: 1px solid var(--border); }
  .pos { font-size: var(--text-sm); line-height: 1.5; }
</style>
