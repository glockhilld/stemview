<!-- Measuring: profile of the pattern or the map with a readout, and the pinned pattern to compare with. The marks on a
     radial profile are the radii of the ring detector; the length of a line can be given to calibrate. -->
<script lang="ts">
  import Icon from "../lib/ui/Icon.svelte";
  import NumberField from "../lib/ui/NumberField.svelte";
  import Plot from "../lib/ui/Plot.svelte";
  import Segmented from "../lib/ui/Segmented.svelte";
  import Toggle from "../lib/ui/Toggle.svelte";
  import Toolbar from "../lib/ui/Toolbar.svelte";
  import type { Profile, Show } from "../measure.svelte";
  import type { Viewer } from "../state.svelte";

  let { v }: { v: Viewer } = $props();
  const m = $derived(v.m);
  const ring = $derived(m.profile === "radial" && v.det?.kind === "ring" ? [v.det.r0 ?? 0, v.det.r1] : []);
  const line = $derived(m.profile === "dp" || m.profile === "map" ? m.line[m.profile] : null);
</script>

<h3 class="section-title">compare</h3>
<Toolbar label="compare">
  <button type="button" disabled={!v.dp} title="keep this pattern to compare others with (b)" onclick={() => m.pin()}>pin DP</button>
  {#if m.ref}
    <Segmented label="pattern shown" value={m.view} onchange={(s: Show) => { m.show = s; }} options={[
      { value: "a", label: "A", title: "the live pattern" }, { value: "b", label: "B", title: `pinned: ${m.ref.name}` },
      { value: "diff", label: "A − B", disabled: !m.comparable,
        title: m.comparable ? "difference per frame (v: next)" : "a sum and a maximum have no difference" }]} />
    <span class="grow muted mono" title={m.ref.name}>B: {m.ref.name}</span>
    <button type="button" class="ghost icon" aria-label="unpin" title="unpin" onclick={() => m.unpin()}><Icon name="close" /></button>
  {/if}
</Toolbar>

<h3 class="section-title">profile</h3>
<Toolbar label="profile" class="wrap">
  <Segmented label="profile" value={m.profile} onchange={(p: Profile) => m.setProfile(p)} options={[
    { value: "off", label: "off" }, { value: "radial", label: "radial", title: "mean of the pattern around the DP centre" },
    { value: "dp", label: "line on DP", title: "drag a line on the diffraction pattern" }, { value: "map", label: "on map", title: "drag a line on the map" }]} />
  {#if m.profile !== "off"}
    <Toggle label="log" checked={m.log} onchange={(on) => { m.log = on; }} />
  {/if}
  {#if line}
    <NumberField label="width" suffix="px" value={m.width} min={1} step={1} width="52px" title="averaged over this many pixels across the line"
                 onchange={(w) => { m.width = Math.max(1, Math.round(w)); }} />
    <NumberField label="is" suffix={m.profile === "map" ? v.calib?.scan_unit : "Å"} value={null} min={0} width="64px"
                 title={m.profile === "map" ? "the true length of this line: sets the scan step" : "the lattice spacing d this line stands for (centre to spot): sets the detector pixel size"}
                 onchange={(x) => m.known(x)} />
  {/if}
</Toolbar>
{#if m.profile !== "off"}
  {#if m.lineText}<div class="mono text">{m.lineText}</div>{/if}
  {#if m.curves.length}
    <Plot curves={m.curves} per={m.axis.per} unit={m.axis.unit} log={m.log} marks={ring} label="profile"
          onmark={(i, x, done) => v.setRadius(i, x, done)} />
  {/if}
{/if}

<style>
  .text { font-size: var(--text-sm); padding: 2px; }
  .grow { font-size: var(--text-xs); }
</style>
