// Select: a choice made with the mouse hands the focus back to the page (arrow keys then reach the app's
// shortcuts); a choice made with the keyboard keeps it.
import { flushSync, mount, unmount } from "svelte";
import { afterEach, expect, test, vi } from "vitest";
import Select from "./Select.svelte";

let comp: ReturnType<typeof mount> | null = null;
afterEach(() => { if (comp) unmount(comp); comp = null; document.body.innerHTML = ""; });

function setup() {
  const onchange = vi.fn();
  comp = mount(Select, { target: document.body, props: { value: "a", onchange, ariaLabel: "dataset",
    options: [{ value: "a", label: "A" }, { value: "b", label: "B" }, { value: "c", label: "C" }] } });
  flushSync();
  const el = document.querySelector("select")!;
  el.focus();
  return { el, onchange };
}
const choose = (el: HTMLSelectElement, v: string) => { el.value = v; el.dispatchEvent(new Event("change", { bubbles: true })); };

test("a mouse choice blurs the select", () => {
  const { el, onchange } = setup();
  expect(document.activeElement).toBe(el);
  el.dispatchEvent(new Event("pointerdown", { bubbles: true }));
  choose(el, "b");
  expect(onchange).toHaveBeenCalledWith("b");
  expect(document.activeElement).not.toBe(el);
});

test("a keyboard choice keeps the focus, also after an earlier mouse press", () => {
  const { el, onchange } = setup();
  el.dispatchEvent(new Event("pointerdown", { bubbles: true }));  // opened with the mouse, then closed unchanged
  el.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
  choose(el, "c");
  expect(onchange).toHaveBeenCalledWith("c");
  expect(document.activeElement).toBe(el);
});
