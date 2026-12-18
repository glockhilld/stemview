// Dark / light theme: data-theme on <html>. Default from prefers-color-scheme (followed live until the user picks
// one); an explicit choice is kept in localStorage. Applied when this module is imported, before the first mount.

export type Theme = "dark" | "light";
export const THEME_KEY = "stemview.theme";

const media = () => (typeof matchMedia === "function" ? matchMedia("(prefers-color-scheme: light)") : null);
const subs = new Set<(t: Theme) => void>();

function stored(): Theme | null {
  try {
    const v = localStorage.getItem(THEME_KEY);
    return v === "dark" || v === "light" ? v : null;
  } catch {
    return null;
  }
}

export function systemTheme(): Theme {
  return media()?.matches ? "light" : "dark";
}

/** The theme in effect: the stored choice, else the system's. */
export function getTheme(): Theme {
  return stored() ?? systemTheme();
}

function apply(t: Theme) {
  if (typeof document === "undefined") return;
  document.documentElement.dataset.theme = t;
  for (const fn of subs) fn(t);
}

/** Pick a theme and keep it (null: forget the choice, follow the system again). */
export function setTheme(t: Theme | null): void {
  try {
    if (t) localStorage.setItem(THEME_KEY, t);
    else localStorage.removeItem(THEME_KEY);
  } catch { /* private mode: not kept */ }
  apply(t ?? systemTheme());
}

export function toggleTheme(): Theme {
  const t: Theme = getTheme() === "dark" ? "light" : "dark";
  setTheme(t);
  return t;
}

/** Called with the new theme on every change; returns unsubscribe. */
export function onTheme(fn: (t: Theme) => void): () => void {
  subs.add(fn);
  return () => subs.delete(fn);
}

if (typeof document !== "undefined") {
  apply(getTheme());
  media()?.addEventListener?.("change", () => { if (!stored()) apply(systemTheme()); });
}
