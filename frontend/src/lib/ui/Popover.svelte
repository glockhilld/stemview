<!-- A trigger button and a native popover (popover="auto": top layer, light dismiss, Esc closes) placed under the
     trigger. For rarely used toolbar controls; `open` is bindable. -->
<script lang="ts">
  import type { Snippet } from "svelte";
  import Icon from "./Icon.svelte";

  interface Props {
    children: Snippet;
    label?: string;                      // trigger text
    trigger?: Snippet;                   // custom trigger content (replaces label)
    heading?: string;                    // title inside the popover
    title?: string;                      // trigger tooltip
    ariaLabel?: string;                  // trigger accessible name when it has no text
    align?: "start" | "end";             // popover edge aligned with the trigger
    chevron?: boolean;
    open?: boolean;
    class?: string;                      // trigger classes ("ghost", "icon")
    width?: string;                      // CSS width of the popover (default: fit content)
  }
  let { children, label, trigger, heading, title, ariaLabel, align = "start", chevron = true,
        open = $bindable(false), class: cls = "", width }: Props = $props();

  const uid = $props.id();
  const id = `pop-${uid}`;
  let btn: HTMLButtonElement;
  let pop: HTMLDivElement;

  // place under the trigger before showing (no width needed: "end" uses `right`), clamp after
  function place() {
    const r = btn.getBoundingClientRect();
    pop.style.top = `${Math.round(r.bottom + 4)}px`;
    if (align === "start") { pop.style.left = `${Math.round(r.left)}px`; pop.style.right = "auto"; }
    else { pop.style.right = `${Math.round(document.documentElement.clientWidth - r.right)}px`; pop.style.left = "auto"; }
  }
  function clampToViewport() {
    const p = pop.getBoundingClientRect(), W = document.documentElement.clientWidth, H = window.innerHeight;
    if (p.right > W - 4) { pop.style.left = `${Math.max(4, W - 4 - p.width)}px`; pop.style.right = "auto"; }
    if (p.left < 4) { pop.style.left = "4px"; pop.style.right = "auto"; }
    if (p.bottom > H - 4) {
      const r = btn.getBoundingClientRect();
      pop.style.top = `${Math.max(4, r.top - 4 - p.height)}px`;
    }
  }
  function beforeToggle(e: ToggleEvent) { if (e.newState === "open") place(); }
  function toggled(e: ToggleEvent) {
    open = e.newState === "open";
    if (open) clampToViewport();
  }

  $effect(() => {                                       // `open` set from outside
    if (!pop || typeof pop.showPopover !== "function") return;
    const shown = pop.matches(":popover-open");
    if (open && !shown) pop.showPopover();
    else if (!open && shown) pop.hidePopover();
  });
</script>

<button bind:this={btn} type="button" class="trigger {cls}" popovertarget={id} {title} aria-label={ariaLabel}
        aria-haspopup="dialog" aria-expanded={open}>
  {#if trigger}{@render trigger()}{:else}{label}{/if}
  {#if chevron}<span class="chev"><Icon name="chevron" size={12} /></span>{/if}
</button>
<div bind:this={pop} {id} popover="auto" class="popover" role="dialog" aria-label={heading ?? label ?? ariaLabel}
     style:width onbeforetoggle={beforeToggle} ontoggle={toggled}>
  {#if heading}<div class="heading">{heading}</div>{/if}
  {@render children()}
</div>

<style>
  .trigger[aria-expanded="true"] { background: var(--surface-hover); }
  .chev { color: var(--fg-muted); display: inline-flex; margin-right: -2px; }
  .popover {
    position: fixed; inset: auto; margin: 0; max-width: min(420px, calc(100vw - 8px));
    max-height: calc(100vh - 16px); overflow: auto;
    padding: 8px 10px; color: var(--fg); font-size: var(--text-sm);
    background: var(--popover); border: 1px solid var(--border); border-radius: var(--radius);
    box-shadow: var(--shadow-lg);
  }
  .popover:popover-open { display: flex; flex-direction: column; gap: 6px; }
  .heading {
    font-size: var(--text-xs); font-weight: 600; letter-spacing: .05em; text-transform: uppercase;
    color: var(--fg-muted);
  }
</style>
