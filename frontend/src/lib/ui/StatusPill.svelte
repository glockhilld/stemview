<!-- Connection status (M2 setStatus): connecting / live / retrying / protocol mismatch / error; server version in
     the tooltip. -->
<script lang="ts" module>
  import type { SocketState } from "../contracts";
  export type PillState = SocketState | "error" | "failed";

  /** [text, tone] of a state, as the M2 client printed it. */
  export function pillText(state: PillState, message?: string): [string, "" | "ok" | "bad"] {
    switch (state) {
      case "connecting": return ["connecting…", ""];
      case "live": return ["live", "ok"];
      case "retrying": return ["disconnected – retrying", "bad"];
      case "mismatch": return ["protocol mismatch – reload the page", "bad"];
      case "error": return [`error: ${message ?? ""}`, "bad"];
      case "failed": return [`failed: ${message ?? ""}`, "bad"];
      case "closed": return ["closed", ""];
    }
  }
</script>

<script lang="ts">
  interface Props {
    state: PillState;
    message?: string;                    // error / mismatch detail (also the tooltip)
    server?: { version: string; protocol: number } | null;
    text?: string;                       // overrides the state's text
  }
  let { state, message, server, text }: Props = $props();
  const shown = $derived(pillText(state, message));
  const tip = $derived(message || (server ? `stemview ${server.version} · protocol ${server.protocol}` : ""));
</script>

<span class="pill {shown[1]}" title={tip || undefined} role="status" aria-live="polite">
  <span class="dot" aria-hidden="true"></span>{text ?? shown[0]}
</span>

<style>
  .pill {
    display: inline-flex; align-items: center; gap: 6px; min-width: 0; max-width: 45vw; height: 22px; padding: 0 9px;
    border-radius: 999px; border: 1px solid var(--border); background: var(--muted-bg); color: var(--fg-muted);
    font-size: var(--text-sm); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .dot { flex: none; width: 7px; height: 7px; border-radius: 50%; background: currentColor; opacity: .8; }
  .ok { color: var(--ok); background: var(--ok-bg); border-color: transparent; }
  .bad { color: var(--bad); background: var(--bad-bg); border-color: transparent; }
</style>
