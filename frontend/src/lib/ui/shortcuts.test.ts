import { afterEach, describe, expect, test, vi } from "vitest";
import type { Shortcut, ShortcutsModule } from "../contracts";
import * as shared from "./shortcuts";
import { createShortcuts, keyParts, matchKey, parseKey } from "./shortcuts";

const ev = (key: string, o: KeyboardEventInit = {}) => new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true, ...o });

test("module satisfies the ShortcutsModule contract", () => {
  const m: ShortcutsModule = shared;
  expect(m.list()).toEqual([]);
});

describe("key strings", () => {
  test("parse", () => {
    expect(parseKey("Shift+ArrowUp")).toEqual({ key: "ArrowUp", ctrl: false, alt: false, shift: true, meta: false });
    expect(parseKey("?").key).toBe("?");
    expect(parseKey("Ctrl++")).toEqual({ key: "+", ctrl: true, alt: false, shift: false, meta: false });
    expect(parseKey("esc").key).toBe("Escape");
    expect(parseKey("Mod+k")).toMatchObject({ key: "k", ctrl: true, meta: false });   // jsdom is not a Mac
  });
  test("named keys: Shift must match", () => {
    expect(matchKey("ArrowUp", ev("ArrowUp"))).toBe(true);
    expect(matchKey("ArrowUp", ev("ArrowUp", { shiftKey: true }))).toBe(false);
    expect(matchKey("Shift+ArrowUp", ev("ArrowUp", { shiftKey: true }))).toBe(true);
    expect(matchKey("Shift+ArrowUp", ev("ArrowUp"))).toBe(false);
    expect(matchKey("Escape", ev("Escape"))).toBe(true);
  });
  test("symbols: Shift belongs to the layout", () => {
    expect(matchKey("?", ev("?", { shiftKey: true }))).toBe(true);
    expect(matchKey("?", ev("?"))).toBe(true);
    expect(matchKey("?", ev("/"))).toBe(false);
  });
  test("letters: case-insensitive, Shift named, e.code fallback", () => {
    expect(matchKey("d", ev("d"))).toBe(true);
    expect(matchKey("d", ev("D", { shiftKey: true }))).toBe(false);
    expect(matchKey("Shift+d", ev("D", { shiftKey: true }))).toBe(true);
    expect(matchKey("Alt+d", ev("∂", { altKey: true, code: "KeyD" }))).toBe(true);
  });
  test("Ctrl / Alt / Meta must match exactly", () => {
    expect(matchKey("d", ev("d", { ctrlKey: true }))).toBe(false);
    expect(matchKey("ArrowUp", ev("ArrowUp", { metaKey: true }))).toBe(false);
    expect(matchKey("Ctrl+d", ev("d", { ctrlKey: true }))).toBe(true);
  });
  test("display parts", () => {
    expect(keyParts("Shift+ArrowUp")).toEqual(["Shift", "↑"]);
    expect(keyParts("Escape")).toEqual(["Esc"]);
    expect(keyParts("?")).toEqual(["?"]);
    expect(keyParts("p")).toEqual(["P"]);
  });
});

describe("registry", () => {
  let off: (() => void)[] = [];
  afterEach(() => { off.forEach((f) => f()); off = []; document.body.innerHTML = ""; });

  const sc = (id: string, keys: string[], run = vi.fn(), when?: () => boolean): Shortcut =>
    ({ id, keys, description: id, group: "g", run, when });

  test("install: runs on window keydown, prevents the default", () => {
    const r = createShortcuts();
    const up = vi.fn();
    off.push(r.register([sc("up", ["ArrowUp"], up)]), r.install());
    const e = ev("ArrowUp");
    document.body.dispatchEvent(e);
    expect(up).toHaveBeenCalledOnce();
    expect(up.mock.calls[0][0]).toBe(e);
    expect(e.defaultPrevented).toBe(true);
    document.body.dispatchEvent(ev("ArrowDown"));
    expect(up).toHaveBeenCalledOnce();
  });
  test("ignores events from inputs, selects and textareas", () => {
    const r = createShortcuts();
    const run = vi.fn();
    off.push(r.register([sc("esc", ["Escape"], run)]), r.install());
    for (const tag of ["input", "select", "textarea"]) {
      const el = document.createElement(tag);
      document.body.append(el);
      el.dispatchEvent(ev("Escape"));
    }
    expect(run).not.toHaveBeenCalled();
    const btn = document.createElement("button");
    document.body.append(btn);
    btn.dispatchEvent(ev("Escape"));                              // buttons are fine
    expect(run).toHaveBeenCalledOnce();
  });
  test("checkboxes and buttons do not block shortcuts; text, number, range, radio inputs do", () => {
    const r = createShortcuts();
    const run = vi.fn();
    off.push(r.register([sc("right", ["ArrowRight"], run)]), r.install());
    const fire = (type: string) => {
      const el = document.createElement("input");
      el.type = type;
      document.body.append(el);
      el.dispatchEvent(ev("ArrowRight"));
    };
    for (const t of ["text", "number", "range", "radio", "search"]) fire(t);
    expect(run).not.toHaveBeenCalled();
    for (const t of ["checkbox", "button", "color"]) fire(t);   // e.g. right after clicking the "inpaint" toggle
    expect(run).toHaveBeenCalledTimes(3);
  });
  test("ignores events already handled", () => {
    const r = createShortcuts();
    const run = vi.fn();
    r.register([sc("x", ["x"], run)]);
    const e = ev("x");
    e.preventDefault();
    expect(r.handle(e)).toBe(false);
    expect(run).not.toHaveBeenCalled();
  });
  test("when() guards; later registrations first; unregister", () => {
    const r = createShortcuts();
    const a = vi.fn(), b = vi.fn();
    let enabled = false;
    r.register([sc("a", ["Escape"], a)]);
    const unB = r.register([sc("b", ["Escape"], b, () => enabled)]);
    expect(r.handle(ev("Escape"))).toBe(true);
    expect([a.mock.calls.length, b.mock.calls.length]).toEqual([1, 0]);   // b's guard is false: a runs
    enabled = true;
    r.handle(ev("Escape"));
    expect([a.mock.calls.length, b.mock.calls.length]).toEqual([1, 1]);   // b registered later wins
    unB();
    r.handle(ev("Escape"));
    expect([a.mock.calls.length, b.mock.calls.length]).toEqual([2, 1]);
    expect(r.handle(ev("q"))).toBe(false);
  });
  test("several keys per shortcut; list in registration order; subscribe", () => {
    const r = createShortcuts();
    const run = vi.fn(), changed = vi.fn();
    const unsub = r.subscribe(changed);
    r.register([sc("help", ["?", "F1"], run), sc("esc", ["Escape"])]);
    r.handle(ev("F1"));
    r.handle(ev("?", { shiftKey: true }));
    expect(run).toHaveBeenCalledTimes(2);
    expect(r.list().map((s) => s.id)).toEqual(["help", "esc"]);
    expect(changed).toHaveBeenCalledOnce();
    unsub();
  });
});
