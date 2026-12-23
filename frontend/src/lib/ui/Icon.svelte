<!-- Small stroke icons (24-unit grid, currentColor). Decorative: aria-hidden; label the button instead. -->
<script lang="ts" module>
  export const ICONS = {
    chevron: "M6 9l6 6 6-6",
    sun: "M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6l1.4 1.4M17 17l1.4 1.4M5.6 18.4 7 17M17 7l1.4-1.4M12 8a4 4 0 1 0 0 8 4 4 0 1 0 0-8z",
    moon: "M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z",
    help: "M12 21a9 9 0 1 0 0-18 9 9 0 1 0 0 18zM9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.3-1 .9-1 1.7M12 17h.01",
    gauge: "M3 13a9 9 0 0 1 18 0M12 13l4-4M5 17h14",
    close: "M6 6l12 12M18 6 6 18",
    sliders: "M4 7h10M18 7h2M4 17h4M12 17h8M16 5v4M10 15v4",
    layers: "M12 3 3 8l9 5 9-5-9-5zM3 13l9 5 9-5",
    keyboard: "M3 6h18v12H3zM7 10h.01M11 10h.01M15 10h.01M7 14h10",
    download: "M12 4v11M7 10l5 5 5-5M5 20h14",
    target: "M12 19a7 7 0 1 0 0-14 7 7 0 1 0 0 14zM12 2v5M12 17v5M2 12h5M17 12h5",
    window: "M14 4h6v6M20 4l-8 8M18 14v5H5V6h5",
  } as const;
  export type IconName = keyof typeof ICONS;
</script>

<script lang="ts">
  let { name, size = 14 }: { name: IconName; size?: number } = $props();
</script>

<svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">
  <path d={ICONS[name]} />
</svg>

<style>
  svg { flex: none; display: block; }
</style>
