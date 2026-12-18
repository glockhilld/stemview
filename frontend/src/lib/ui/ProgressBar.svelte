<!-- Thin progress bar along the top edge of its positioned container (M2 .busy): layer download, virtual image. -->
<script lang="ts">
  interface Props { value: number; active?: boolean; label?: string }   // value: 0-100
  let { value, active = true, label = "progress" }: Props = $props();
  const pct = $derived(Math.max(0, Math.min(100, value || 0)));
</script>

{#if active}
  <div class="progress" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100}
       aria-valuenow={Math.round(pct)}>
    <div class="bar" style:width="{pct}%"></div>
  </div>
{/if}

<style>
  .progress { position: absolute; left: 0; right: 0; top: 0; height: 3px; z-index: 2; pointer-events: none; }
  .bar { height: 100%; background: var(--brand); border-radius: 0 2px 2px 0; transition: width .3s; }
</style>
