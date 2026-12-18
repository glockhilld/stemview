// InfoTables rendering in jsdom; expected strings from the M2 renderTable / kvValue / cellText / colHead.
import { flushSync, mount, unmount } from "svelte";
import { afterEach, expect, test, vi } from "vitest";
import type { InfoTablesProps } from "../contracts";
import type { Calib, Table } from "../protocol";
import InfoTables from "./InfoTables.svelte";

const calib: Calib = {
  centre: [100, 120], k_per_px: 0.44, k_unit: "mrad", ht_kv: 200, mrad_per_px: 0.44, inv_nm_per_px: 0.1754,
  scan_step: 0.5, scan_unit: "nm",
};

const tables: Table[] = [
  {
    kind: "kv", title: "strain at pixel", note: null, rows: [
      { label: "εxx", value: 0.42, sigma: 0.05, unit: "%", digits: 2, signed: true, warn: false },
      { label: "εyy", value: -0.1, unit: "%", digits: 2, signed: true, warn: true },
      { label: "θ", value: null, unit: "°", digits: 1, signed: false, warn: true },
      { label: "fit", value: "ok", unit: "px", digits: 0, signed: false, warn: false },
      { label: "text k", value: "n/a", unit: "k", digits: 0, signed: false, warn: false },
      { label: "|g|", value: 112.4, unit: "k", digits: 1, signed: false, warn: false },
      { label: "n", value: 12, unit: "", digits: 0, signed: true, warn: false },
      { label: "zero", value: 0, unit: "", digits: 1, signed: true, warn: false },
    ],
  },
  {
    kind: "table", title: "<b>spots</b> & co", key_label: "spot", note: "no fit <here>",
    columns: [{ name: "#", unit: "", digits: 0 }, { name: "|g|", unit: "k", digits: 1 }, { name: "resid", unit: "px", digits: 2 }],
    rows: [
      { key: 0, cells: [0, 112.4, 0.5], style: null, warn: [] },
      { key: "a", cells: [1, null, 3.14159], style: "muted", warn: [2] },
      { key: null, cells: ["x<y", 10, null], style: null, warn: [] },
    ],
  },
];

let comp: ReturnType<typeof mount> | null = null;
afterEach(() => { if (comp) unmount(comp); comp = null; document.body.innerHTML = ""; });

function render(p: Partial<InfoTablesProps> = {}) {
  const target = document.createElement("div");
  document.body.append(target);
  comp = mount(InfoTables, { target, props: { tables, calib, kUnit: "mrad", hoverKey: null, ...p } });
  flushSync();
  return target;
}
const cells = (el: Element, sel: string) => [...el.querySelectorAll(sel)].map((c) => c.textContent);

test("kv rows: sign, sigma, units, null, text, k conversion, warn", () => {
  const el = render();
  const kv = el.querySelector("table.kv")!;
  expect(cells(kv, "td:first-child")).toEqual(["εxx", "εyy", "θ", "fit", "text k", "|g|", "n", "zero"]);
  expect(cells(kv, "td:last-child")).toEqual(
    ["+0.42 ± 0.05 %", "-0.10 %", "—", "ok px", "n/a", "49.46 mrad", "+12", "0.0"]);
  const v = [...kv.querySelectorAll("td:last-child")];
  expect(v[1].className).toContain("hi");
  expect(v[2].className).toContain("muted");                       // null: muted, not warn (as M2)
  expect(v[2].className).not.toContain("hi");
  expect(v[0].className).not.toContain("hi");
});

test("grid: headers with units, k column converted, warn cells, muted rows, keys", () => {
  const el = render();
  const g = el.querySelector("table.grid")!;
  expect(cells(g, "th")).toEqual(["#", "|g| mrad", "resid px"]);
  const rows = [...g.querySelectorAll("tbody tr")];
  expect(rows.map((r) => cells(r, "td"))).toEqual([["0", "49.46", "0.50"], ["1", "", "3.14"], ["x<y", "4.40", ""]]);
  expect(rows.map((r) => r.getAttribute("data-key"))).toEqual(["0", "a", null]);
  expect(rows[1].classList.contains("muted")).toBe(true);
  expect(rows[1].querySelectorAll("td")[2].classList.contains("hi")).toBe(true);
  expect(rows[0].querySelector(".hi")).toBeNull();
  expect(el.querySelector(".note")!.textContent).toBe("no fit <here>");
});

test("k unit px", () => {
  const el = render({ kUnit: "px" });
  expect(cells(el.querySelector("table.grid")!, "th")[1]).toBe("|g| px");
  expect(cells(el.querySelector("table.kv")!, "td:last-child")[5]).toBe("112.4 px");
  expect(cells(el.querySelector("table.grid")!, "tbody tr:first-child td")[1]).toBe("112.4");
});

test("text is escaped", () => {
  const el = render();
  const h = [...el.querySelectorAll("h3")];
  expect(h.map((x) => x.textContent)).toEqual(["strain at pixel", "<b>spots</b> & co"]);
  expect(h[1].querySelector("b")).toBeNull();
  expect(h[1].innerHTML).toBe("&lt;b&gt;spots&lt;/b&gt; &amp; co");
  expect(el.querySelector("table.grid tbody tr:last-child td")!.innerHTML).toBe("x&lt;y");
});

test("hover: highlight by key (number or string), report enter / leave", () => {
  const onhoverkey = vi.fn();
  const el = render({ hoverKey: "0", onhoverkey });
  const rows = [...el.querySelectorAll("table.grid tbody tr")];
  expect(rows.map((r) => r.classList.contains("hl"))).toEqual([true, false, false]);
  rows[1].dispatchEvent(new MouseEvent("mouseenter"));
  rows[1].dispatchEvent(new MouseEvent("mouseleave"));
  rows[2].dispatchEvent(new MouseEvent("mouseenter"));             // unkeyed rows do not report
  expect(onhoverkey.mock.calls).toEqual([["a"], [null]]);
});
