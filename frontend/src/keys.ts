// The app's keyboard shortcuts: one table (lib/ui/shortcuts.ts) drives the key handler and the help panel.

import type { Shortcut } from "./lib/contracts";
import type { Viewer } from "./state.svelte";

export interface UiToggles {
  help(): void;
  perf(): void;
  theme(): void;
}

const ARROWS: [string, number, number, string][] = [
  ["ArrowUp", -1, 0, "up"], ["ArrowDown", 1, 0, "down"], ["ArrowLeft", 0, -1, "left"], ["ArrowRight", 0, 1, "right"],
];

export function appShortcuts(v: Viewer, ui: UiToggles): Shortcut[] {
  const hasSel = () => v.sel != null;
  return [
    ...ARROWS.map(([k, dy, dx, name]): Shortcut => ({
      id: `move.${name}`, keys: [k], description: `move the locked pixel / ROI ${name}`, group: "selection",
      run: () => v.move(dy, dx), when: hasSel,
    })),
    ...ARROWS.map(([k, dy, dx, name]): Shortcut => ({
      id: `move10.${name}`, keys: [`Shift+${k}`], description: `move ${name} by 10`, group: "selection",
      run: () => v.move(10 * dy, 10 * dx), when: hasSel,
    })),
    { id: "unlock", keys: ["Escape"], description: "unlock (hover follows the pointer again)", group: "selection",
      run: () => v.unlock() },
    { id: "mode", keys: ["r"], description: "point / ROI mode", group: "selection",
      run: () => v.setMode(v.mode === "point" ? "roi" : "point") },
    { id: "axes", keys: ["k"], description: "k axes on / off", group: "diffraction",
      run: () => { v.showAxes = !v.showAxes; } },
    { id: "mask", keys: ["m"], description: "mask on / off", group: "diffraction",
      run: () => { v.showMask = !v.showMask; } },
    { id: "pin", keys: ["b"], description: "pin this pattern as B", group: "diffraction", run: () => v.m.pin() },
    { id: "compare", keys: ["v"], description: "show A, B, A − B in turn", group: "diffraction", run: () => v.m.next(), when: () => v.m.ref != null },
    { id: "fft", keys: ["s"], description: "spectrum (FFT) of the map on / off", group: "views", run: () => { v.m.fft = !v.m.fft; } },
    { id: "fit", keys: ["f"], description: "fit both views", group: "views", run: () => v.fitViews() },
    { id: "help", keys: ["?"], description: "this help", group: "general", run: () => ui.help() },
    { id: "perf", keys: ["p"], description: "performance panel", group: "general", run: () => ui.perf() },
    { id: "theme", keys: ["t"], description: "dark / light theme", group: "general", run: () => ui.theme() },
  ];
}
