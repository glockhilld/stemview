<!-- Contrast by hand: the histogram of the image shown with the two display limits as marks to drag; a double click goes
     back to the automatic limits. -->
<script lang="ts">
  import type { Histogram } from "../lib/contracts";
  import { histogramCurve } from "../lib/profile";
  import { fmt } from "../lib/units";
  import Plot from "../lib/ui/Plot.svelte";

  interface Props {
    hist: Histogram;
    lo: number;
    hi: number;
    label: string;
    onlimits: (lo: number, hi: number, done: boolean) => void;
    onauto?: () => void;
  }
  let { hist, lo, hi, label, onlimits, onauto }: Props = $props();
  const curves = $derived([{ curve: histogramCurve(hist) }]);
  // values of a counting image are binned on a log scale: so are the marks
  const to = (v: number) => (hist.log ? Math.log10(Math.max(v, hist.lo || 1e-30)) : v);
  const ends = $derived(curves[0].curve.x);
  const from = (x: number) => x <= ends[0] ? (hist.log && hist.zeros ? 0 : hist.lo) : x >= ends[ends.length - 1] ? hist.hi : hist.log ? 10 ** x : x;
</script>

<div title={`drag the limits${onauto ? "; double click: automatic" : ""}`}>
  <Plot {curves} {label} log fill height={78} marks={[to(lo), to(hi)]} xtext={(x) => fmt(from(x))} ondblclick={onauto} axis={hist.log ? (x) => `1e${+x.toFixed(1)}` : undefined}
        onmark={(i, x, done) => { const v = from(x); if (i) onlimits(Math.min(lo, v), v, done); else onlimits(v, Math.max(hi, v), done); }} />
</div>

<style>
  div { width: 300px; }
</style>
