<!-- Result.tables rendered generically (port of the M2 renderTable): kv tables (value ± sigma unit, signed,
     digits, warn) and grid tables (unit in the header, "k" converted to the k unit, warn cells, muted rows, notes).
     Keyed rows highlight when `hoverKey` matches and report hover through `onhoverkey`. Text only, no {@html}. -->
<script lang="ts">
  import type { InfoTablesProps } from "../contracts";
  import { sameKey } from "../overlay/draw";
  import { cellText, colHead, kvValue } from "./tables";

  let { tables, calib, kUnit, hoverKey, onhoverkey }: InfoTablesProps = $props();
</script>

<div class="info-tables">
  {#each tables as t, ti (ti)}
    <h3 class="section-title">{t.title}</h3>
    {#if t.note}<div class="note">{t.note}</div>{/if}
    {#if t.kind === "kv"}
      <table class="kv">
        <tbody>
          {#each t.rows as r, ri (ri)}
            {@const v = kvValue(r, calib, kUnit)}
            <tr><td>{r.label}</td><td class={v.cls || undefined}>{v.text}</td></tr>
          {/each}
        </tbody>
      </table>
    {:else if t.kind === "table"}
      <table class="grid">
        <thead>
          <tr>{#each t.columns as c, ci (ci)}<th>{colHead(c, calib, kUnit)}</th>{/each}</tr>
        </thead>
        <tbody>
          {#each t.rows as r, ri (ri)}
            {@const key = r.key}
            {@const warn = new Set(r.warn ?? [])}
            {#if key == null}
              <tr class:muted={r.style === "muted"}>
                {#each r.cells as v, i (i)}<td class:hi={warn.has(i)}>{cellText(v, t.columns[i], calib, kUnit)}</td>{/each}
              </tr>
            {:else}
              <tr data-key={String(key)} class:muted={r.style === "muted"} class:hl={sameKey(key, hoverKey)}
                  onmouseenter={() => onhoverkey?.(key)} onmouseleave={() => onhoverkey?.(null)}>
                {#each r.cells as v, i (i)}<td class:hi={warn.has(i)}>{cellText(v, t.columns[i], calib, kUnit)}</td>{/each}
              </tr>
            {/if}
          {/each}
        </tbody>
      </table>
    {/if}
  {/each}
</div>

<style>
  .info-tables { min-width: 0; }
  .note { color: var(--fg-muted); font-size: var(--text-sm); margin: 0 0 3px; }
  table {
    border-collapse: collapse; width: 100%;
    font: 11.5px/1.45 var(--font-mono); font-variant-numeric: tabular-nums;
  }
  .kv td { padding: 1px 4px; }
  .kv td:first-child { color: var(--fg-muted); width: 70px; }
  .grid th {
    color: var(--fg-muted); font-weight: normal; text-align: right; white-space: nowrap;
    padding: 1px 4px; border-bottom: 1px solid var(--border);
  }
  .grid td { text-align: right; padding: 1px 4px; white-space: nowrap; }
  .grid tr.muted { color: var(--fg-muted); }
  .grid tbody tr[data-key] { cursor: default; }
  tr.hl td { background: var(--hl); }
  tr.hl td:first-child { border-radius: 4px 0 0 4px; }
  tr.hl td:last-child { border-radius: 0 4px 4px 0; }
  td.hi { color: var(--warn); }
  td.muted { color: var(--fg-muted); }
</style>
