// Keyboard shortcuts: one table drives the keydown handler and the help panel (HelpPanel.svelte).
// Key strings: optional modifiers joined with "+", then the KeyboardEvent.key value: "ArrowUp", "Shift+ArrowUp",
// "Escape", "?", "Ctrl+k", "Mod+s" (Mod = Cmd on macOS, Ctrl elsewhere). Letters match case-insensitively and
// Shift must be named ("Shift+d"); for other single characters ("?", "+", "[") Shift is part of the layout and
// is ignored. Ctrl / Alt / Meta must match exactly.

import type { Shortcut, ShortcutsModule } from "../contracts";

export interface ParsedKey { key: string; ctrl: boolean; alt: boolean; shift: boolean; meta: boolean }

const isMac = () => typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

const KEY_ALIASES: Record<string, string> = {
  esc: "Escape", space: " ", spacebar: " ", up: "ArrowUp", down: "ArrowDown", left: "ArrowLeft",
  right: "ArrowRight", del: "Delete", return: "Enter", plus: "+",
};

export function parseKey(spec: string): ParsedKey {
  const m = /^((?:(?:ctrl|control|alt|option|shift|meta|cmd|mod)\+)*)(.+)$/i.exec(spec);
  const mods = (m ? m[1] : "").toLowerCase().split("+").filter(Boolean);
  let key = m ? m[2] : spec;
  key = KEY_ALIASES[key.toLowerCase()] ?? key;
  const has = (...n: string[]) => mods.some((x) => n.includes(x));
  const mod = has("mod");
  return {
    key,
    ctrl: has("ctrl", "control") || (mod && !isMac()),
    alt: has("alt", "option"),
    shift: has("shift"),
    meta: has("meta", "cmd") || (mod && isMac()),
  };
}

const isLetter = (k: string) => k.length === 1 && k.toLowerCase() !== k.toUpperCase();

/** Whether keydown `e` is the key string / parsed key `spec`. */
export function matchKey(spec: string | ParsedKey, e: KeyboardEvent): boolean {
  const s = typeof spec === "string" ? parseKey(spec) : spec;
  if (e.ctrlKey !== s.ctrl || e.altKey !== s.alt || e.metaKey !== s.meta) return false;
  if (s.key.length === 1) {
    if (isLetter(s.key)) {
      const code = `Key${s.key.toUpperCase()}`;            // Alt on macOS changes e.key, not e.code
      return e.shiftKey === s.shift && (e.key.toLowerCase() === s.key.toLowerCase() || e.code === code);
    }
    if (/\d/.test(s.key) && e.code === `Digit${s.key}` && e.shiftKey === s.shift) return true;
    return e.key === s.key && (!s.shift || e.shiftKey);    // "?" is typed with Shift on most layouts
  }
  return e.shiftKey === s.shift && e.key === s.key;
}

/** Display parts of a key string for <kbd> chips: "Shift+ArrowUp" -> ["Shift", "↑"]. */
export function keyParts(spec: string): string[] {
  const s = parseKey(spec), mac = isMac(), out: string[] = [];
  if (s.ctrl) out.push(mac ? "⌃" : "Ctrl");
  if (s.alt) out.push(mac ? "⌥" : "Alt");
  if (s.shift) out.push(mac ? "⇧" : "Shift");
  if (s.meta) out.push(mac ? "⌘" : "Meta");
  const names: Record<string, string> = {
    ArrowUp: "↑", ArrowDown: "↓", ArrowLeft: "←", ArrowRight: "→", Escape: "Esc", " ": "Space", Enter: "Enter",
  };
  out.push(names[s.key] ?? (s.key.length === 1 ? s.key.toUpperCase() : s.key));
  return out;
}

/** Events from text entry and form controls are not shortcuts. */
/** Input types that do not use the keys themselves (arrows, letters): shortcuts work while one has focus, e.g.
 *  after clicking a checkbox. Text-like inputs, number and range (arrows step), radios (arrows select) keep them. */
const KEYLESS_INPUTS = new Set(["checkbox", "button", "submit", "reset", "image", "color", "file"]);

export function fromInput(e: Event): boolean {
  const t = e.target as HTMLElement | null;
  if (!t || typeof t !== "object") return false;
  const tag = t.tagName;
  if (tag === "INPUT") return !KEYLESS_INPUTS.has(((t as HTMLInputElement).type || "text").toLowerCase());
  return tag === "SELECT" || tag === "TEXTAREA" || t.isContentEditable === true;
}

function popoverOpen(): boolean {
  try {
    return typeof document !== "undefined" && !!document.querySelector(":popover-open");
  } catch {
    return false;                                         // selector unsupported
  }
}

export interface ShortcutRegistry extends ShortcutsModule {
  /** Runs the shortcut for `e` if any (later registrations first); true when one ran. */
  handle(e: KeyboardEvent): boolean;
  /** Called after register / unregister; returns unsubscribe. */
  subscribe(fn: () => void): () => void;
}

/** A shortcut table. The app uses the shared one below; tests and demos may make their own. */
export function createShortcuts(target: Pick<Window, "addEventListener" | "removeEventListener"> | null =
  typeof window !== "undefined" ? window : null): ShortcutRegistry {
  let table: Shortcut[] = [];
  const subs = new Set<() => void>();
  const changed = () => { for (const fn of subs) fn(); };

  function handle(e: KeyboardEvent): boolean {
    if (e.defaultPrevented || e.isComposing || fromInput(e)) return false;
    if (e.key === "Escape" && popoverOpen()) return false;   // the browser closes the popover
    for (let i = table.length - 1; i >= 0; i--) {
      const s = table[i];
      if (!s.keys.some((k) => matchKey(k, e))) continue;
      if (s.when && !s.when()) continue;
      e.preventDefault();
      s.run(e);
      return true;
    }
    return false;
  }

  return {
    register(s: Shortcut[]) {
      const added = [...s];
      table = [...table, ...added];
      changed();
      return () => { table = table.filter((x) => !added.includes(x)); changed(); };
    },
    list: () => [...table],
    install() {
      if (!target) return () => {};
      const fn = (e: Event) => { handle(e as KeyboardEvent); };
      target.addEventListener("keydown", fn);
      return () => target.removeEventListener("keydown", fn);
    },
    handle,
    subscribe(fn: () => void) { subs.add(fn); return () => { subs.delete(fn); }; },
  };
}

/** The app's shortcut table. */
export const shortcuts: ShortcutRegistry = createShortcuts();
export const register = shortcuts.register;
export const list = shortcuts.list;
export const install = shortcuts.install;
