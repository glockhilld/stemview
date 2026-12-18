<!-- Labelled checkbox (inpaint, mask, k axes, overlay groups, fixed size). `checked` bindable. -->
<script lang="ts">
  interface Props {
    checked: boolean;
    label: string;
    title?: string;
    disabled?: boolean;
    onchange?: (checked: boolean) => void;
  }
  let { checked = $bindable(), label, title, disabled = false, onchange }: Props = $props();

  function changed(e: Event) {
    checked = (e.currentTarget as HTMLInputElement).checked;
    onchange?.(checked);
  }
</script>

<label class="toggle" class:disabled {title}>
  <input type="checkbox" {checked} {disabled} onchange={changed} />
  <span>{label}</span>
</label>

<style>
  .toggle {
    display: inline-flex; align-items: center; gap: 5px; flex: none; height: var(--h-control);
    padding: 0 2px; font-size: var(--text-sm); cursor: pointer; user-select: none;
  }
  .disabled { opacity: .5; cursor: default; }
</style>
