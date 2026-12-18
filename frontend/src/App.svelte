<!-- stemview client (M3): three columns (real space | diffraction | info) with splitters, header with dataset and
     status, shortcuts from one table (help panel generated from it), debug performance panel. State and
     interaction: state.svelte.ts. -->
<script lang="ts">
  import { onMount } from "svelte";
  import { fetchDatasets, fetchDetector, fetchLayer, fetchOverlay } from "./lib/api";
  import { readHash, writeHash } from "./lib/hash";
  import { perf } from "./lib/perf";
  import { DatasetSocket } from "./lib/socket";
  import HelpPanel from "./lib/ui/HelpPanel.svelte";
  import Layout from "./lib/ui/Layout.svelte";
  import PerfPanel from "./lib/ui/PerfPanel.svelte";
  import { shortcuts } from "./lib/ui/shortcuts";
  import { toggleTheme } from "./lib/ui/theme";
  import { appShortcuts } from "./keys";
  import DiffractionPanel from "./panels/DiffractionPanel.svelte";
  import Header from "./panels/Header.svelte";
  import InfoPanel from "./panels/InfoPanel.svelte";
  import RealSpacePanel from "./panels/RealSpacePanel.svelte";
  import { Viewer } from "./state.svelte";

  const v = new Viewer({
    fetchDatasets, fetchLayer, fetchDetector, fetchOverlay, readHash, writeHash,
    createSocket: (ds, h) => new DatasetSocket(ds, h),
  });
  // debugging from the console (as M2's window.stemview)
  (window as unknown as { stemview: Viewer }).stemview = v;

  let helpOpen = $state(false);
  let perfOpen = $state(false);

  // the dataset names the tab / window (the desktop app adds the connection name to the window title)
  $effect(() => { document.title = v.ds ? `${v.ds.name} — stemview` : "stemview"; });

  onMount(() => {
    const off = shortcuts.register(appShortcuts(v, {
      help: () => { helpOpen = !helpOpen; },
      perf: () => { perfOpen = !perfOpen; },
      theme: () => { toggleTheme(); },
    }));
    const uninstall = shortcuts.install();
    void v.boot();
    return () => { off(); uninstall(); v.destroy(); };
  });
</script>

<Layout>
  {#snippet header()}<Header {v} bind:helpOpen bind:perfOpen />{/snippet}
  {#snippet left()}<RealSpacePanel {v} />{/snippet}
  {#snippet centre()}<DiffractionPanel {v} />{/snippet}
  {#snippet right()}<InfoPanel {v} />{/snippet}
</Layout>

<HelpPanel bind:open={helpOpen} />
{#if perfOpen}<PerfPanel {perf} floating onclose={() => { perfOpen = false; }} />{/if}
