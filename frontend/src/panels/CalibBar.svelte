<!-- Calibration tool of the diffraction panel: the circle on the DP (dragged there or typed here), the convergence
     semi-angle it stands for, voltage and scan step; apply for the session, copy for the config. -->
<script lang="ts">
  import NumberField from "../lib/ui/NumberField.svelte";
  import Toolbar from "../lib/ui/Toolbar.svelte";
  import { calibToml, type CalibTool } from "../calibration.svelte";
  import type { Viewer } from "../state.svelte";

  let { v, cal }: { v: Viewer; cal: CalibTool } = $props();
  let copied = $state(false);
  async function copy() {
    await navigator.clipboard.writeText(calibToml(v.ds!.calib));
    copied = true;
    setTimeout(() => { copied = false; }, 1500);
  }
</script>

<Toolbar label="calibration" class="wrap">
  <NumberField label="centre y" width="62px" value={+cal.circle.cy.toFixed(2)} title="put the circle on the edge of the bright-field disk: drag inside to move it, its edge to resize it"
               onchange={(x) => { cal.circle.cy = x; }} />
  <NumberField label="x" width="62px" value={+cal.circle.cx.toFixed(2)} onchange={(x) => { cal.circle.cx = x; }} />
  <NumberField label="r" suffix="px" width="62px" min={0.5} value={+cal.circle.r.toFixed(2)} onchange={(x) => { cal.circle.r = Math.max(0.5, x); }} />
  <NumberField label="= semi-angle" suffix="mrad" width="58px" min={0} value={cal.semi} title="convergence semi-angle of the probe: the radius of the disk; 0 = leave the pixel size as it is"
               onchange={(x) => { cal.semi = x; }} />
  <NumberField label="HT" suffix="kV" width="54px" min={0} value={cal.ht} title="accelerating voltage (0 = unknown): needed to convert between mrad and 1/nm"
               onchange={(x) => { cal.ht = x; }} />
  <NumberField label="scan step" suffix={v.calib?.scan_unit} width="62px" min={0} value={cal.step} title="0 = unknown" onchange={(x) => { cal.step = x; }} />
  <span class="muted">{cal.mradPerPx ? `${+cal.mradPerPx.toPrecision(4)} mrad/px` : ""}</span>
  <button type="button" class="primary" disabled={v.status.state !== "live"} title="use these values until the server stops" onclick={() => v.applyCalib()}>apply</button>
  <button type="button" title="copy the [calib] table with the values in use, for the dataset's config" onclick={copy}>{copied ? "copied" : "copy TOML"}</button>
</Toolbar>
