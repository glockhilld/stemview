<!-- Options of the centre-of-mass maps: detector rotation and flip (part of the calibration, with the fit offered),
     beam drift, high-pass of the iCoM, pose; what was left out. Sliders update the map while they move. -->
<script lang="ts">
  import Icon from "../lib/ui/Icon.svelte";
  import NumberField from "../lib/ui/NumberField.svelte";
  import Popover from "../lib/ui/Popover.svelte";
  import Select from "../lib/ui/Select.svelte";
  import Slider from "../lib/ui/Slider.svelte";
  import Toggle from "../lib/ui/Toggle.svelte";
  import type { Viewer } from "../state.svelte";

  let { v }: { v: Viewer } = $props();
  const rot = $derived(v.calib?.rotation_deg ?? null);
  const info = $derived(v.live?.com);
  const fit = $derived(v.rotationFit);
  const longest = $derived(v.ds ? Math.max(...v.ds.shape) : 1);
  const off = $derived(v.status.state !== "live");               // the server keeps the calibration
  let turning = $state<number | null>(null);                  // the slider's value while it moves
  // the slider runs over octaves: 0 = off, then from the scan's length down to 2 px
  const octaves = $derived(Math.max(1, Math.round(4 * Math.log2(longest / 2))));
  const toPx = (s: number) => (s <= 0 ? 0 : +(longest / 2 ** ((s - 1) / 4)).toPrecision(3));
  const fromPx = (px: number) => (px <= 0 ? 0 : Math.round(4 * Math.log2(longest / px)) + 1);
</script>

<Popover ariaLabel="CoM options" title="centre of mass: rotation, drift, high-pass" heading="centre of mass" class="ghost icon"
         chevron={false}>
  {#snippet trigger()}<Icon name="sliders" />{/snippet}
  <Slider label="rotation" value={turning ?? rot ?? 0} min={-180} max={180} step={0.5} disabled={off} text={turning == null && rot == null ? "unknown" : `${turning ?? rot}°`}
          title="turns detector axes into scan axes, clockwise; saved in the session's calibration"
          oninput={(d) => { turning = d; v.setRotation({ rotation_deg: d }, false); }}
          onchange={(d) => { turning = null; v.setRotation({ rotation_deg: d }); }} />
  <div class="row">
    <NumberField ariaLabel="rotation in degrees" suffix="°" value={rot} min={-180} max={180} disabled={off} onchange={(d) => v.setRotation({ rotation_deg: d })} />
    <Toggle label="flip" checked={v.calib?.flip === true} disabled={off} onchange={(on) => v.setRotation({ flip: on })}
            title="the detector image is mirrored (y axis), applied before the rotation" />
    <button type="button" class="ghost" disabled={off} title="+180°: the other sign of the potential (the fit cannot tell them apart)"
            onclick={() => v.setRotation({ rotation_deg: v.turned(rot ?? 0) })}>+180°</button>
  </div>
  {#if fit?.ok}
    <div class="row"><span class="muted">curl-free at {fit.rotation_deg}°{fit.flip == null ? ", flip not determined" : fit.flip ? ", flipped" : ", not flipped"}</span>
      <button type="button" disabled={off} title="use this rotation; +180° is as good" onclick={() => v.useFit()}>use</button></div>
  {:else if fit}<div class="muted">no rotation found: {fit.reason}</div>{/if}
  <Toggle label="subtract drift" checked={v.com.descan} onchange={(on) => v.setCom({ descan: on })}
          title="subtract the best plane: offset and movement of the beam over the scan (iCoM always does)" />
  {#if v.quantity === "icom"}
    <Slider label="high-pass" value={fromPx(v.com.highpass)} min={0} max={octaves} text={v.com.highpass ? `${v.com.highpass} px` : "off"}
            title="damps structures of the iCoM larger than this many scan pixels"
            oninput={(s) => v.setCom({ highpass: toPx(s) }, false)} onchange={(s) => v.setCom({ highpass: toPx(s) })} />
  {/if}
  {#if v.ds && v.ds.n_poses > 1}
    <Select label="pose" value={String(v.com.pose)} options={Array.from({ length: v.ds.n_poses }, (_, k) => ({ value: String(k), label: String(k) }))}
            title="poses have their own centre and drift: they are not summed" onchange={(k) => v.setCom({ pose: +k })} />
  {/if}
  {#if info}
    <div class="muted">{info.region}{info.bad.hot + info.bad.dead ? ` · left out: ${info.bad.hot} hot, ${info.bad.dead} dead pixel(s)` : ""}</div>
  {/if}
</Popover>

<style>
  .row { display: flex; align-items: center; gap: 6px; }
  .muted { font-size: var(--text-xs); }
</style>
