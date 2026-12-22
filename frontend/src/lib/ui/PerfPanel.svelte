<!-- Debug panel: the six performance metrics live (last / p50 / p95 / n) against the targets of docs/frontend.md;
     values over target in red. Enables recording detail (perf.enabled) while mounted. -->
<script lang="ts" module>
  import type { Metric } from "../contracts";

  export const METRICS: { id: Metric; label: string; target: number | null }[] = [
    { id: "dp.client", label: "hover → DP (client)", target: 8 },
    { id: "dp.server", label: "DP server", target: null },
    { id: "dp.network", label: "DP network", target: null },
    { id: "display.update", label: "contrast / colormap", target: 4 },
    { id: "virtual.live", label: "detector drag → map", target: 100 },
    { id: "layer.switch", label: "layer switch (cached)", target: 30 },
    { id: "frame", label: "frame (zoom / pan)", target: 1000 / 60 },
  ];

  export function ms(v: number): string {
    if (!Number.isFinite(v)) return "—";
    return v < 10 ? v.toFixed(2) : v < 100 ? v.toFixed(1) : v.toFixed(0);
  }
</script>

<script lang="ts">
  import type { MetricStats, PerfModule } from "../contracts";
  import Icon from "./Icon.svelte";

  interface Props { perf: PerfModule; onclose?: () => void; floating?: boolean }
  let { perf, onclose, floating = false }: Props = $props();

  const empty = (): MetricStats => ({ last: NaN, p50: NaN, p95: NaN, n: 0 });
  let stats = $state<Record<Metric, MetricStats>>(
    Object.fromEntries(METRICS.map((m) => [m.id, empty()])) as Record<Metric, MetricStats>);
  $effect(() => {
    perf.enabled = true;
    stats = perf.stats();
    const off = perf.subscribe(() => { stats = perf.stats(); });
    return () => { off(); perf.enabled = false; };
  });

  const over = (v: number, t: number | null, n: number) => t != null && n > 0 && v > t;
  const fps = $derived(stats.frame?.n && stats.frame.p50 > 0 ? Math.round(1000 / stats.frame.p50) : null);
</script>

<section class="perf" class:floating aria-label="performance">
  <div class="head">
    <span class="title"><Icon name="gauge" size={13} /> performance{#if fps != null}<span class="muted"> · {fps} fps</span>{/if}</span>
    {#if onclose}
      <button type="button" class="ghost icon" aria-label="close the performance panel" onclick={onclose}>
        <Icon name="close" size={13} />
      </button>
    {/if}
  </div>
  <table>
    <thead><tr><th class="l">ms</th><th>last</th><th>p50</th><th>p95</th><th>n</th><th>target</th></tr></thead>
    <tbody>
      {#each METRICS as m (m.id)}
        {@const s = stats[m.id] ?? empty()}
        <tr>
          <td class="l" title={m.id}>{m.label}</td>
          <td class:bad={over(s.last, m.target, s.n)}>{s.n ? ms(s.last) : "—"}</td>
          <td class:bad={over(s.p50, m.target, s.n)}>{s.n ? ms(s.p50) : "—"}</td>
          <td class:bad={over(s.p95, m.target, s.n)}>{s.n ? ms(s.p95) : "—"}</td>
          <td class="muted">{s.n}</td>
          <td class="muted">{m.target == null ? "" : "< " + ms(m.target)}</td>
        </tr>
      {/each}
    </tbody>
  </table>
</section>

<style>
  .perf {
    font-size: var(--text-sm); background: var(--popover); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 6px 8px 8px; box-shadow: var(--shadow);
  }
  .floating { position: fixed; right: 12px; bottom: 12px; z-index: 20; box-shadow: var(--shadow-lg); }
  .head { display: flex; align-items: center; justify-content: space-between; min-height: 22px; margin-bottom: 2px; }
  .title { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }
  .title .muted { font-weight: normal; }
  table { border-collapse: collapse; font: 11.5px/1.5 var(--font-mono); font-variant-numeric: tabular-nums; }
  th { color: var(--fg-muted); font-weight: normal; text-align: right; padding: 0 0 2px 12px; border-bottom: 1px solid var(--border); }
  td { text-align: right; padding: 1px 0 0 12px; }
  .l { text-align: left; padding-left: 0; font-family: var(--font-sans); }
  .bad { color: var(--bad); font-weight: 600; }
</style>
