<!-- Help (toggle with "?"): the shortcut table grouped by `group`, generated from the registry, plus mouse hints.
     A native popover centred on the page: Esc or a click outside closes it; `open` bindable. -->
<script lang="ts" module>
  /** Mouse hints of the M2 help list. */
  export const MOUSE_HELP: [string, string][] = [
    ["hover the map", "live DP"],
    ["click the map", "lock / unlock the pixel"],
    ["wheel", "zoom at the cursor"],
    ["right / middle drag, Shift+drag", "pan"],
    ["double click", "fit the image"],
    ["ROI mode: drag on the map", "summed DP over the rectangle (or type y0 / x0 / h / w)"],
    ["ROI fixed size", "the ROI follows the cursor; click = lock, drag = move"],
    ["hover an overlay item or a table row", "both light up"],
    ["virtual detector", "ring / disk / rect drawn on the DP, or a preset of the dataset's analysis"],
  ];
</script>

<script lang="ts">
  import { untrack } from "svelte";
  import type { Shortcut } from "../contracts";
  import Icon from "./Icon.svelte";
  import { keyParts, shortcuts as shared, type ShortcutRegistry } from "./shortcuts";

  interface Props {
    open?: boolean;
    registry?: Pick<ShortcutRegistry, "list" | "subscribe">;
    mouse?: [string, string][];
    title?: string;
  }
  let { open = $bindable(false), registry = shared, mouse = MOUSE_HELP, title = "Keyboard and mouse" }: Props = $props();

  let version = $state(0);
  // register() may run inside another component's effect: bump without making that effect depend on `version`
  $effect(() => registry.subscribe(() => untrack(() => { version++; })));

  const groups = $derived.by(() => {
    void version;
    const out = new Map<string, Shortcut[]>();
    for (const s of registry.list()) {
      if (!out.has(s.group)) out.set(s.group, []);
      out.get(s.group)!.push(s);
    }
    return [...out];
  });

  let pop: HTMLDivElement;
  $effect(() => {
    if (!pop || typeof pop.showPopover !== "function") return;
    const shown = pop.matches(":popover-open");
    if (open && !shown) pop.showPopover();
    else if (!open && shown) pop.hidePopover();
  });
</script>

<div bind:this={pop} popover="auto" class="help" role="dialog" aria-label={title}
     ontoggle={(e) => { open = e.newState === "open"; }}>
  <div class="head">
    <h2>{title}</h2>
    <button type="button" class="ghost icon" aria-label="close" onclick={() => { open = false; }}>
      <Icon name="close" />
    </button>
  </div>
  <div class="body">
    {#each groups as [group, items] (group)}
      <section>
        <h3 class="section-title">{group}</h3>
        <table>
          <tbody>
            {#each items as s (s.id)}
              <tr>
                <td class="keys">
                  {#each s.keys as k, i (k)}
                    {#if i}<span class="or">/</span>{/if}
                    {#each keyParts(k) as part, j (j)}<kbd>{part}</kbd>{/each}
                  {/each}
                </td>
                <td>{s.description}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </section>
    {/each}
    {#if mouse.length}
      <section>
        <h3 class="section-title">mouse</h3>
        <table>
          <tbody>
            {#each mouse as [what, does], i (i)}
              <tr><td class="keys what">{what}</td><td>{does}</td></tr>
            {/each}
          </tbody>
        </table>
      </section>
    {/if}
  </div>
</div>

<style>
  .help {
    width: min(720px, calc(100vw - 32px)); max-height: calc(100vh - 64px); padding: 0; overflow: hidden;
    color: var(--fg); background: var(--popover); border: 1px solid var(--border); border-radius: calc(var(--radius) + 2px);
    box-shadow: var(--shadow-lg);
  }
  .help:popover-open { display: flex; flex-direction: column; }
  .help::backdrop { background: rgba(0, 0, 0, .25); }
  .head {
    display: flex; align-items: center; justify-content: space-between; padding: 8px 8px 8px 16px;
    border-bottom: 1px solid var(--border);
  }
  h2 { margin: 0; font-size: var(--text); font-weight: 600; }
  .body { overflow: auto; padding: 10px 16px 14px; columns: 2 300px; column-gap: 24px; }
  section { break-inside: avoid; margin-bottom: 10px; }
  table { border-collapse: collapse; width: 100%; font-size: var(--text-sm); }
  td { padding: 3px 0; vertical-align: top; }
  .keys { white-space: nowrap; padding-right: 12px; width: 1%; }
  .keys kbd + kbd { margin-left: 2px; }
  .what { color: var(--fg-muted); white-space: normal; width: 42%; }
  .or { color: var(--fg-muted); margin: 0 4px; }
</style>
