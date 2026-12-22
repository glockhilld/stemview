// HelpPanel (generated from a shortcut registry) and PerfPanel (metrics vs targets) in jsdom.
import { flushSync, mount, unmount } from "svelte";
import { afterEach, expect, test } from "vitest";
import type { Metric, MetricStats, PerfModule } from "../contracts";
import HelpPanel from "./HelpPanel.svelte";
import PerfPanel from "./PerfPanel.svelte";
import { createShortcuts } from "./shortcuts";

let comps: ReturnType<typeof mount>[] = [];
afterEach(() => { comps.forEach((c) => unmount(c)); comps = []; document.body.innerHTML = ""; });
const target = () => document.body.appendChild(document.createElement("div"));

test("help panel: shortcuts grouped by group, updated on register", () => {
  const reg = createShortcuts(null);
  const el = target();
  comps.push(mount(HelpPanel, { target: el, props: { registry: reg, mouse: [] } }));
  flushSync();
  expect(el.querySelectorAll("section").length).toBe(0);
  const run = () => {};
  reg.register([
    { id: "up", keys: ["ArrowUp"], description: "move up", group: "selection", run },
    { id: "help", keys: ["?"], description: "this help", group: "general", run },
    { id: "up10", keys: ["Shift+ArrowUp"], description: "move up by 10", group: "selection", run },
  ]);
  flushSync();
  const sections = [...el.querySelectorAll("section")];
  expect(sections.map((s) => s.querySelector("h3")!.textContent)).toEqual(["selection", "general"]);
  expect([...sections[0].querySelectorAll("tr")].map((r) => r.lastElementChild!.textContent)).toEqual(["move up", "move up by 10"]);
  expect([...sections[0].querySelectorAll("tr")[1].querySelectorAll("kbd")].map((k) => k.textContent)).toEqual(["Shift", "↑"]);
});

test("perf panel: seven metrics, over target in red, enabled while mounted", () => {
  const s = (last: number, p50: number, p95: number, n: number): MetricStats => ({ last, p50, p95, n });
  const stats: Record<Metric, MetricStats> = {
    "dp.client": s(5, 6, 9.5, 120), "dp.server": s(40, 30, 80, 120), "dp.network": s(2, 2, 3, 120),
    "display.update": s(1, 1.5, 2, 10), "virtual.live": s(20, 25, 40, 50), "layer.switch": s(0, 0, 0, 0), frame: s(16, 16.5, 25, 300),
  };
  const perf: PerfModule = { enabled: false, record() {}, stats: () => stats, subscribe: () => () => {} };
  const el = target();
  const c = mount(PerfPanel, { target: el, props: { perf } });
  flushSync();
  expect(perf.enabled).toBe(true);
  const rows = [...el.querySelectorAll("tbody tr")];
  expect(rows.length).toBe(7);
  const cellsOf = (i: number) => [...rows[i].querySelectorAll("td")];
  expect(cellsOf(0).map((td) => td.textContent)).toEqual(["hover → DP (client)", "5.00", "6.00", "9.50", "120", "< 8.00"]);
  expect(cellsOf(0).map((td) => td.classList.contains("bad"))).toEqual([false, false, false, true, false, false]);
  expect(cellsOf(1).some((td) => td.classList.contains("bad"))).toBe(false);      // no target for the server
  expect(cellsOf(5).map((td) => td.textContent).slice(1, 5)).toEqual(["—", "—", "—", "0"]);
  expect(cellsOf(6).map((td) => td.classList.contains("bad")).slice(1, 4)).toEqual([false, false, true]);
  unmount(c);
  expect(perf.enabled).toBe(false);
});
