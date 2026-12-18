<!-- Dark / light switch (lib/ui/theme.ts: system default, choice kept in localStorage). -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import { getTheme, onTheme, toggleTheme, type Theme } from "./theme";

  let theme = $state<Theme>(getTheme());
  $effect(() => onTheme((t) => { theme = t; }));
  const next = $derived(theme === "dark" ? "light" : "dark");
</script>

<button type="button" class="ghost icon" aria-label="switch to the {next} theme" title="{next} theme"
        onclick={() => { theme = toggleTheme(); }}>
  <Icon name={theme === "dark" ? "sun" : "moon"} />
</button>
