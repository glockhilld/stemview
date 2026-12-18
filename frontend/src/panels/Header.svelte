<!-- Header: dataset select and summary, connection status (server version in the tooltip), performance / help
     buttons and the theme switch. -->
<script lang="ts">
  import type { Viewer } from "../state.svelte";
  import { datasetUrl } from "../lib/hash";
  import Icon from "../lib/ui/Icon.svelte";
  import Popover from "../lib/ui/Popover.svelte";
  import Select from "../lib/ui/Select.svelte";
  import StatusPill from "../lib/ui/StatusPill.svelte";
  import ThemeToggle from "../lib/ui/ThemeToggle.svelte";

  interface Props { v: Viewer; helpOpen: boolean; perfOpen: boolean }
  let { v, helpOpen = $bindable(), perfOpen = $bindable() }: Props = $props();

  const options = $derived(v.datasets.map((d) => ({ value: d.id, label: d.name, title: d.id })));
  let windowsOpen = $state(false);

  /** A dataset in a new window: a browser tab, or a window of the desktop app (which turns window.open requests
   *  for this server into app windows). */
  function openWindow(id: string) {
    window.open(datasetUrl(location, id, v.kUnit), "_blank");
    windowsOpen = false;
  }
</script>

<span class="brand">stemview</span>
<Select ariaLabel="dataset" title="dataset" value={v.ds?.id ?? ""} {options} maxWidth="320px"
        disabled={!v.datasets.length} onchange={(id) => { void v.openDataset(id); }} />
<Popover ariaLabel="open a dataset in a new window" title="open a dataset in a new window" heading="new window"
         class="ghost icon" chevron={false} bind:open={windowsOpen}>
  {#snippet trigger()}<Icon name="window" />{/snippet}
  {#each v.datasets as d (d.id)}
    <button type="button" class="ghost ds" title={d.id} onclick={() => openWindow(d.id)}>
      {d.name}{#if d.id === v.ds?.id}<span class="muted"> · this window</span>{/if}
    </button>
  {/each}
</Popover>
<span class="ds-info muted" title={v.dsSummary}>{v.dsSummary}</span>
<span class="spacer"></span>
<StatusPill state={v.pill.state} message={v.pill.message} server={v.status.server} />
<button type="button" class="ghost icon" aria-label="performance panel" title="performance (p)"
        aria-pressed={perfOpen} onclick={() => { perfOpen = !perfOpen; }}><Icon name="gauge" /></button>
<button type="button" class="ghost icon" aria-label="help" title="help (?)"
        onclick={() => { helpOpen = !helpOpen; }}><Icon name="help" /></button>
<ThemeToggle />

<style>
  .brand { font-weight: 700; letter-spacing: .02em; color: var(--brand); flex: none; }
  .ds-info { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: var(--text-sm); }
  .spacer { flex: 1; }
  .ds { justify-content: flex-start; text-align: left; max-width: 360px; white-space: nowrap; overflow: hidden;
        text-overflow: ellipsis; }
</style>
