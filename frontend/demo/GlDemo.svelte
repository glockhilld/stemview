<!-- Dev-only demo / benchmark of lib/gl: a 1000x1000 float map (NaNs, negatives) and a 512x512 sparse Poisson
     DP, display controls, an overlay drawn with v.px, pointer readout, live timings, a benchmark and a
     pixel-exactness self-test (GPU output vs the M2 CPU colouring rule). window.__gl exposes them. -->
<script lang="ts">
  import { tick } from "svelte";
  import ImageView from "../src/lib/gl/ImageView.svelte";
  import Colorbar from "../src/lib/gl/Colorbar.svelte";
  import { CMAPS, NAN_RGB, lut, lutIndex } from "../src/lib/gl/colormaps";
  import { fitTransform, zoomAt } from "../src/lib/gl/transform";
  import type { DrawStats } from "../src/lib/gl/renderer";
  import type { Display, ImageData2D, OverlayFn, PointerPos, Scale } from "../src/lib/contracts";

  type Id = "map" | "dp";

  // ------------------------------------------------------------------ synthetic data
  function rng(seed: number) {
    let s = seed >>> 0;
    return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
  }

  function makeMap(n = 1000, seed = 1): ImageData2D {
    const d = new Float32Array(n * n), rnd = rng(seed);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      let v = 0.8 * Math.sin(j / 37) * Math.cos(i / 53) + (0.3 * (j - n / 2)) / n + 0.05 * (rnd() - 0.5);
      if ((i - 300) ** 2 + (j - 700) ** 2 < 60 * 60) v = NaN;            // NaN disk
      if ((i * n + j) % 9973 === 0) v = NaN;                             // scattered NaNs
      if (i < 16 && j < 16) v = (i + j) % 2 ? 1 : -1;                    // checkerboard: pixel edges at high zoom
      d[i * n + j] = v;
    }
    return { data: d, width: n, height: n };
  }

  const DP_N = 512, DP_C = 256;
  const spots: [number, number][] = [];
  for (let a = -8; a <= 8; a++) for (let b = -8; b <= 8; b++) {
    const y = DP_C + 37 * a - 11 * b, x = DP_C + 9 * a + 41 * b;
    if ((a || b) && Math.hypot(y - DP_C, x - DP_C) < 225) spots.push([Math.round(y) + 0.5, Math.round(x) + 0.5]);
  }

  function makeDP(n = DP_N, seed = 7): ImageData2D {
    const lam = new Float64Array(n * n).fill(0.02), rnd = rng(seed);
    const add = (cy: number, cx: number, amp: number, sig: number, R: number) => {
      for (let i = Math.max(0, Math.floor(cy - R)); i < Math.min(n, Math.ceil(cy + R)); i++)
        for (let j = Math.max(0, Math.floor(cx - R)); j < Math.min(n, Math.ceil(cx + R)); j++) {
          const r2 = (i + 0.5 - cy) ** 2 + (j + 0.5 - cx) ** 2;
          lam[i * n + j] += amp * Math.exp(-r2 / (2 * sig * sig));
        }
    };
    add(DP_C, DP_C, 3000, 7, 40);
    for (const [y, x] of spots) add(y, x, 60 * Math.exp(-Math.hypot(y - DP_C, x - DP_C) / 120), 1.6, 7);
    const d = new Float32Array(n * n);
    for (let k = 0; k < n * n; k++) {
      const l = lam[k];
      if (l < 30) {                                                       // Knuth
        let p = 1, c = -1;
        const L = Math.exp(-l);
        do { c++; p *= rnd(); } while (p > L);
        d[k] = c;
      } else {
        const g = Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
        d[k] = Math.max(0, Math.round(l + Math.sqrt(l) * g));
      }
    }
    return { data: d, width: n, height: n };
  }

  const map0 = makeMap(), dp0 = makeDP();
  let mapImg = $state.raw<ImageData2D | null>(map0);
  let dpImg = $state.raw<ImageData2D | null>(dp0);
  const dpMax = dp0.data.reduce((m, v) => Math.max(m, v), 0);
  const dpZeros = dp0.data.reduce((m, v) => m + (v === 0 ? 1 : 0), 0) / dp0.data.length;
  const disp = $state<Record<Id, Display>>({
    map: { cmap: "RdBu_r", vmin: -1.1, vmax: 1.1, scale: "linear" },
    dp: { cmap: "inferno", vmin: 0, vmax: dpMax, scale: "log" },
  });
  const units: Record<Id, string> = { map: "%", dp: "counts" };

  // ------------------------------------------------------------------ views, hover, overlay
  const apis = $state<Record<Id, ReturnType<typeof ImageView> | undefined>>({ map: undefined, dp: undefined });
  let hover = $state<Record<Id, PointerPos | null>>({ map: null, dp: null });
  let ovVersion = $state<Record<Id, number>>({ map: 0, dp: 0 });
  let sync = $state(false);
  let noGl = $state(false);
  let tooLarge = $state.raw<ImageData2D | null>(null);

  const marks: [number, number][] = [[0, 0], [7, 3], [499, 499], [300, 700], [999, 999], [120, 860]];

  function circle(c: CanvasRenderingContext2D, x: number, y: number, r: number) {
    c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI); c.stroke();
  }

  const mapOverlay: OverlayFn = (c, v) => {
    c.lineWidth = v.px(1.5);
    c.font = `${v.px(11)}px ui-monospace, Menlo, monospace`;
    for (const [i, j] of marks) {
      c.strokeStyle = "#00e5ff";
      circle(c, j + 0.5, i + 0.5, v.px(7));                               // screen-constant ring at the centre
      if (v.scale > 12) { c.strokeStyle = "#ffd54a"; circle(c, j + 0.5, i + 0.5, 0.5); }   // inscribed circle
      c.fillStyle = "#00e5ff";
      c.beginPath(); c.arc(j + 0.5, i + 0.5, v.px(1.5), 0, 2 * Math.PI); c.fill();
      c.fillStyle = "#fff";
      c.fillText(`(${i}, ${j})`, j + 0.5 + v.px(9), i + 0.5 - v.px(9));
    }
    const h = hover.map;
    if (h?.inside) {
      c.strokeStyle = "#ffffff"; c.lineWidth = v.px(1);
      c.strokeRect(Math.floor(h.x), Math.floor(h.y), 1, 1);
    }
  };

  const dpOverlay: OverlayFn = (c, v) => {
    c.lineWidth = v.px(1.2);
    c.strokeStyle = "rgba(0,229,255,.8)";
    for (const [y, x] of spots) circle(c, x, y, 4);
    c.setLineDash([v.px(4), v.px(3)]);
    c.strokeStyle = "rgba(255,255,255,.6)";
    for (const r of [60, 120, 180]) circle(c, DP_C, DP_C, r);
    c.setLineDash([]);
    c.font = `${v.px(11)}px ui-monospace, Menlo, monospace`;
    c.fillStyle = "#fff";
    for (const r of [60, 120, 180]) c.fillText(`r ${r} px`, DP_C + r * 0.71 + v.px(3), DP_C - r * 0.71 - v.px(3));
    const h = hover.dp;
    if (h?.inside) {
      c.strokeStyle = "#7CFC00"; c.lineWidth = v.px(1);
      c.strokeRect(Math.floor(h.x), Math.floor(h.y), 1, 1);
    }
  };

  // left-button callbacks: the sequence of the last gesture, e.g. "down move×12 up" or "down click"
  let events = $state<Record<Id, string>>({ map: "–", dp: "–" });
  let moves: Record<Id, number> = { map: 0, dp: 0 };
  function logEvent(id: Id, type: string, p: PointerPos) {
    const at = `(${p.x.toFixed(2)}, ${p.y.toFixed(2)}${p.inside ? "" : ", outside"})`;
    if (type === "down") { moves[id] = 0; events[id] = `down ${at}`; }
    else if (type === "move") { moves[id]++; events[id] = events[id].replace(/ move×\d+.*$/, "") + ` move×${moves[id]} ${at}`; }
    else events[id] += ` ${type} ${at}`;
  }

  function onhover(id: Id, p: PointerPos | null) {
    hover[id] = p;
    ovVersion[id]++;
  }

  function readout(id: Id): string {
    const p = hover[id], img = id === "map" ? mapImg : dpImg;
    if (!p || !img) return " ";
    const i = Math.floor(p.y), j = Math.floor(p.x);
    const v = p.inside ? img.data[i * img.width + j] : undefined;
    return `x ${p.x.toFixed(3)}  y ${p.y.toFixed(3)}  pixel (i ${i}, j ${j})` +
      (p.inside ? `  value ${v !== v ? "NaN" : +(v as number).toPrecision(5)} ${units[id]}` : "  (outside)");
  }

  // ------------------------------------------------------------------ timings
  class Stat {
    v: number[] = [];
    push(x: number) { this.v.push(x); if (this.v.length > 300) this.v.shift(); }
    q(p: number) {
      if (!this.v.length) return NaN;
      const s = [...this.v].sort((a, b) => a - b);
      return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
    }
    get last() { return this.v.length ? this.v[this.v.length - 1] : NaN; }
  }
  const METRICS = ["draw", "gl", "upload", "display→drawn", "display draw", "frame interval", "overlay"] as const;
  type Metric = (typeof METRICS)[number];
  const stats: Record<Id, Record<Metric, Stat>> = {
    map: Object.fromEntries(METRICS.map((m) => [m, new Stat()])) as Record<Metric, Stat>,
    dp: Object.fromEntries(METRICS.map((m) => [m, new Stat()])) as Record<Metric, Stat>,
  };
  const pendingDisplay: Record<Id, number> = { map: 0, dp: 0 };
  const lastTransformFrame: Record<Id, number> = { map: 0, dp: 0 };
  const waiters: Record<Id, ((s: DrawStats) => void)[]> = { map: [], dp: [] };
  let statsTick = $state(0);
  setInterval(() => statsTick++, 250);

  function onstats(id: Id, s: DrawStats) {
    const now = performance.now(), S = stats[id];
    S.draw.push(s.total);
    if (!s.overlayOnly) S.gl.push(s.gl);
    if (s.image) S.upload.push(s.upload);
    if (s.overlay) S.overlay.push(s.overlay);
    if (s.display && !s.image) {
      S["display draw"].push(s.total);
      if (pendingDisplay[id]) { S["display→drawn"].push(now - pendingDisplay[id]); pendingDisplay[id] = 0; }
    }
    if (s.transform) {
      const dt = now - lastTransformFrame[id];
      if (dt < 100) S["frame interval"].push(dt);
      lastTransformFrame[id] = now;
    }
    const w = waiters[id];
    waiters[id] = [];
    for (const f of w) f(s);
  }
  const NO_DRAW: DrawStats = { total: NaN, upload: NaN, gl: NaN, overlay: NaN, image: false, display: false, transform: false, overlayOnly: false };
  const nextDraw = (id: Id, timeout = 1000) => new Promise<DrawStats>((res) => {
    const tm = setTimeout(() => res(NO_DRAW), timeout);
    waiters[id].push((s) => { clearTimeout(tm); res(s); });
  });

  function changed(id: Id) { pendingDisplay[id] = performance.now(); }

  const fmtMs = (x: number) => (x !== x ? "–" : x < 10 ? x.toFixed(2) : x.toFixed(1));

  // ------------------------------------------------------------------ pixel-exactness self-test
  interface Check { view: Id; label: string; n: number; bad: number; off1: number; edge: number; outside: number }

  function check(id: Id, label: string): Check {
    const api = apis[id]!, img = (id === "map" ? mapImg : dpImg)!, d = disp[id], L = lut(d.cmap);
    const snap = api.snapshot(), { data, width: W, height: H, kx, ky, t } = snap;
    const r: Check = { view: id, label, n: 0, bad: 0, off1: 0, edge: 0, outside: 0 };
    const step = Math.max(1, Math.floor(Math.sqrt((W * H) / 250000)));
    for (let y = 0; y < H; y += step) for (let x = 0; x < W; x += step) {
      const ix = ((x + 0.5) / kx - t.ox) / t.scale, iy = ((y + 0.5) / ky - t.oy) / t.scale, o = 4 * (y * W + x);
      // device pixel centres (almost) on a pixel edge may go either way in float32: skip them
      const tol = 2e-3 * Math.max(1, 1 / (t.scale * Math.min(kx, ky)));
      if (Math.abs(ix - Math.round(ix)) < tol || Math.abs(iy - Math.round(iy)) < tol) { r.edge++; continue; }
      if (!(ix >= 0 && iy >= 0 && ix < img.width && iy < img.height)) {
        if (data[o + 3] !== 0) r.outside++;
        continue;
      }
      r.n++;
      const v = img.data[Math.floor(iy) * img.width + Math.floor(ix)];
      let want: number[];
      if (v !== v) want = [...NAN_RGB];
      else { const q = lutIndex(v, d.vmin, d.vmax, d.scale); want = [L[3 * q], L[3 * q + 1], L[3 * q + 2]]; }
      if (data[o] === want[0] && data[o + 1] === want[1] && data[o + 2] === want[2] && data[o + 3] === 255) continue;
      if (v === v) {                                                       // f32 vs f64 at an index boundary
        const q = lutIndex(v, d.vmin, d.vmax, d.scale);
        const near = [q - 1, q + 1].some((k) => k >= 0 && k < 256 && data[o] === L[3 * k] && data[o + 1] === L[3 * k + 1] && data[o + 2] === L[3 * k + 2]);
        if (near) { r.off1++; continue; }
      }
      r.bad++;
    }
    return r;
  }

  let checks = $state<Check[]>([]);

  async function selfTest(): Promise<Check[]> {
    const out: Check[] = [];
    const saved = { map: { ...disp.map }, dp: { ...disp.dp } };
    for (const id of ["map", "dp"] as Id[]) {
      const api = apis[id]!, img = (id === "map" ? mapImg : dpImg)!;
      api.fit();
      const t0 = api.getTransform();
      const W = t0.scale * img.width + 2 * t0.ox, H = t0.scale * img.height + 2 * t0.oy;   // view size (fit)
      const views: [string, () => void][] = [
        ["fit", () => api.fit()],
        ["zoom x2.37 off-centre", () => api.setTransform(zoomAt(fitTransform(W, H, img.width, img.height), W * 0.31, H * 0.62, 2.37))],
        ["zoom x41.3 (pixel edges)", () => api.setTransform(zoomAt(fitTransform(W, H, img.width, img.height), W * 0.123, H * 0.087, 41.3))],
        ["zoom out x0.21", () => api.setTransform(zoomAt(fitTransform(W, H, img.width, img.height), W / 2, H / 2, 0.21))],
      ];
      const displays: Partial<Display>[] = id === "map"
        ? [{ scale: "linear", cmap: "RdBu_r", vmin: -1.1, vmax: 1.1 }, { scale: "sqrt", cmap: "viridis", vmin: -0.2, vmax: 0.9 },
           { scale: "log", cmap: "PiYG", vmin: 0, vmax: 1 }, { scale: "linear", cmap: "gray", vmin: 0.3, vmax: 0.3 }]
        : [{ scale: "log", cmap: "inferno", vmin: 0, vmax: dpMax }, { scale: "sqrt", cmap: "magma", vmin: 1, vmax: 300 },
           { scale: "linear", cmap: "gray", vmin: 0, vmax: 20 }];
      for (const [vl, setView] of views) {
        setView();
        for (const dd of displays) {
          Object.assign(disp[id], dd);
          await tick();
          out.push(check(id, `${vl}; ${dd.scale} ${dd.cmap} [${dd.vmin}, ${dd.vmax}]`));
        }
      }
      api.fit();
      Object.assign(disp[id], saved[id]);
    }
    checks = out;
    return out;
  }

  // ------------------------------------------------------------------ benchmark
  interface BenchResult { [k: string]: number | string }
  let bench = $state<BenchResult | null>(null);
  let running = $state("");

  const median = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
  const p95 = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(0.95 * s.length))]; };
  const frameWait = () => new Promise((r) => requestAnimationFrame(() => r(null)));

  async function runBench(): Promise<BenchResult> {
    const res: BenchResult = {};
    const id: Id = "map", d = disp.map, saved = { ...d };
    apis.map!.fit();
    await frameWait();
    for (const s of [false, true]) {
      sync = s;
      await tick();
      const lat: number[] = [], cost: number[] = [], gl: number[] = [];
      for (let k = 0; k < 60; k++) {
        running = `display ${s ? "(GPU sync)" : ""} ${k}`;
        const t0 = performance.now();
        if (k % 3 === 2) d.cmap = CMAPS[(k / 3) % CMAPS.length | 0];
        else d.vmax = saved.vmax * (1 + 0.01 * (k % 7 + 1));       // always a new value
        const st = await nextDraw(id);
        lat.push(performance.now() - t0); cost.push(st.total); gl.push(st.gl);
      }
      const tag = s ? "sync" : "cpu";
      res[`display draw ${tag} p50`] = median(cost); res[`display draw ${tag} p95`] = p95(cost);
      res[`display change→drawn ${tag} p50`] = median(lat); res[`display change→drawn ${tag} p95`] = p95(lat);
    }
    Object.assign(d, saved);
    for (const s of [false, true]) {
      sync = s;
      await tick();
      const up: number[] = [], tot: number[] = [], lat: number[] = [];
      for (let k = 0; k < 30; k++) {
        running = `upload ${s ? "(GPU sync)" : ""} ${k}`;
        const t0 = performance.now();
        mapImg = { ...map0 };                         // a new object, same size: texSubImage2D
        const st = await nextDraw(id);
        lat.push(performance.now() - t0); up.push(st.upload); tot.push(st.total);
      }
      const tag = s ? "sync" : "cpu";
      res[`upload 1000² ${tag} p50`] = median(up); res[`upload+draw 1000² ${tag} p50`] = median(tot);
      res[`upload+draw 1000² ${tag} p95`] = p95(tot); res[`image change→drawn ${tag} p50`] = median(lat);
    }
    // a new size: texture re-allocated (texStorage2D) + refit
    sync = true;
    await tick();
    const other = makeMap(999, 3);
    mapImg = other;
    let st = await nextDraw(id);
    res["upload+draw 999² new size (sync)"] = st.total;
    mapImg = map0;
    st = await nextDraw(id);
    res["upload+draw 1000² new size (sync)"] = st.total;
    sync = false;
    await tick();

    // pan (synthetic right-button drag) and wheel zoom, events at ~250 Hz, frames as the display allows
    const cv = document.querySelector<HTMLCanvasElement>("#view-map canvas.ov")!;
    const b = cv.getBoundingClientRect(), cx = b.left + b.width / 2, cy = b.top + b.height / 2;
    for (const mode of ["pan", "zoom"] as const) {
      running = mode;
      apis.map!.fit();
      await frameWait();
      const frames: number[] = [], costs: number[] = [];
      const collect = (s: DrawStats) => { if (s.transform) { frames.push(performance.now()); costs.push(s.total); } };
      const ev = (type: string, x: number, y: number, buttons: number) => cv.dispatchEvent(new PointerEvent(type, {
        pointerId: 99, clientX: x, clientY: y, button: type === "pointermove" ? -1 : 2, buttons, bubbles: true,
      }));
      let k = 0, done = false;
      const hook = async () => { while (!done) collect(await nextDraw(id)); };
      void hook();
      if (mode === "pan") ev("pointerdown", cx, cy, 2);
      const t0 = performance.now();
      await new Promise<void>((resolve) => {
        const iv = setInterval(() => {
          k++;
          if (mode === "pan") ev("pointermove", cx + 150 * Math.sin(k / 40), cy + 100 * Math.cos(k / 55), 2);
          else cv.dispatchEvent(new WheelEvent("wheel", { clientX: cx + 50, clientY: cy - 30, deltaY: k % 300 < 150 ? -12 : 12, bubbles: true, cancelable: true }));
          if (performance.now() - t0 > 3000) { clearInterval(iv); resolve(); }
        }, 4);
      });
      if (mode === "pan") ev("pointerup", cx, cy, 0);
      done = true;
      const dur = (frames[frames.length - 1] - frames[0]) / 1000;
      const iv = frames.slice(1).map((f, i) => f - frames[i]);
      res[`${mode}: events`] = k;
      res[`${mode}: fps`] = (frames.length - 1) / dur;
      res[`${mode}: frame interval p50`] = median(iv);
      res[`${mode}: frame interval p95`] = p95(iv);
      res[`${mode}: draw cost p50`] = median(costs);
      res[`${mode}: draw cost max`] = Math.max(...costs);
    }
    apis.map!.fit();
    running = "";
    bench = res;
    return res;
  }

  function glInfo(): string {
    const gl = document.createElement("canvas").getContext("webgl2");
    if (!gl) return "WebGL2 unavailable";
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    const r = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    return `${r}; MAX_TEXTURE_SIZE ${gl.getParameter(gl.MAX_TEXTURE_SIZE)}; dpr ${devicePixelRatio}`;
  }
  const info = glInfo();

  // tests the "too large" message: one row longer than MAX_TEXTURE_SIZE
  function showTooLarge() {
    const gl = document.createElement("canvas").getContext("webgl2");
    const max = gl ? (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) : 16384;
    tooLarge = tooLarge ? null : { data: new Float32Array(max + 1), width: max + 1, height: 1 };
  }

  // tests the "no WebGL2" message: getContext("webgl2") returns null while that view mounts
  async function showNoGl() {
    if (noGl) { noGl = false; return; }
    const orig = HTMLCanvasElement.prototype.getContext;
    (HTMLCanvasElement.prototype as any).getContext = function (this: HTMLCanvasElement, type: string, ...a: unknown[]) {
      return type === "webgl2" ? null : (orig as (...x: unknown[]) => unknown).call(this, type, ...a);
    };
    noGl = true;
    await tick();
    HTMLCanvasElement.prototype.getContext = orig;
  }

  (window as unknown as { __gl: unknown }).__gl = {
    selfTest, runBench, apis, disp, stats, info,
    get bench() { return bench; }, get checks() { return checks; },
  };
</script>

{#snippet controls(id: Id)}
  {@const d = disp[id]}
  <label>cmap
    <select value={d.cmap} onchange={(e) => { changed(id); d.cmap = e.currentTarget.value; }}>
      {#each CMAPS as c (c)}<option value={c}>{c}</option>{/each}
    </select>
  </label>
  <label>scale
    <select value={d.scale} onchange={(e) => { changed(id); d.scale = e.currentTarget.value as Scale; }}>
      {#each ["linear", "log", "sqrt"] as s (s)}<option value={s}>{s}</option>{/each}
    </select>
  </label>
  <label>vmin <input type="number" step="any" value={d.vmin}
    oninput={(e) => { const v = +e.currentTarget.value; if (e.currentTarget.value !== "" && v === v) { changed(id); d.vmin = v; } }} /></label>
  <label>vmax <input type="number" step="any" value={d.vmax}
    oninput={(e) => { const v = +e.currentTarget.value; if (e.currentTarget.value !== "" && v === v) { changed(id); d.vmax = v; } }} /></label>
  <button onclick={() => apis[id]?.fit()}>fit</button>
  <button onclick={() => { if (id === "map") mapImg = mapImg ? null : map0; else dpImg = dpImg ? null : dp0; }}>
    {(id === "map" ? mapImg : dpImg) ? "clear" : "show"}</button>
  <button onclick={() => apis[id]?.simulateContextLoss(800)}>lose context</button>
{/snippet}

<main>
  <header>
    <h1>lib/gl demo</h1>
    <span class="muted">{info}</span>
    <label><input type="checkbox" bind:checked={sync} /> GPU-sync timings</label>
    <button onclick={() => selfTest()} disabled={!!running}>pixel self-test</button>
    <button onclick={() => runBench()} disabled={!!running}>benchmark</button>
    <button onclick={showTooLarge}>too-large image</button>
    <button onclick={showNoGl}>no-WebGL2 view</button>
    {#if running}<span class="muted">running: {running}</span>{/if}
  </header>

  <div class="views">
    {#each [["map", "Map 1000×1000 (NaN disk, negatives)"], ["dp", `DP 512×512 sparse Poisson (${(dpZeros * 100).toFixed(1)} % zeros)`]] as [id, title] (id)}
      {@const k = id as Id}
      <section>
        <div class="bar"><b>{title}</b> {@render controls(k)}</div>
        <div class="viewbox" id={"view-" + k}>
          <ImageView
            bind:this={apis[k]}
            image={k === "map" ? mapImg : dpImg}
            display={disp[k]}
            overlay={k === "map" ? mapOverlay : dpOverlay}
            overlayVersion={ovVersion[k]}
            syncTiming={sync}
            onhover={(p) => onhover(k, p)}
            ondown={(p) => logEvent(k, "down", p)}
            onmove={(p) => logEvent(k, "move", p)}
            onup={(p) => logEvent(k, "up", p)}
            onclick={(p) => logEvent(k, "click", p)}
            onstats={(s) => onstats(k, s)}
          />
        </div>
        <Colorbar display={disp[k]} unit={units[k]} />
        <div class="readout">{readout(k)}</div>
        <div class="readout muted">left button: {events[k]}</div>
      </section>
    {/each}
  </div>

  {#if tooLarge || noGl}
    <div class="views">
      {#if tooLarge}<section><div class="viewbox small"><ImageView image={tooLarge} display={disp.map} /></div></section>{/if}
      {#if noGl}<section><div class="viewbox small"><ImageView image={map0} display={disp.map} /></div></section>{/if}
    </div>
  {/if}

  <div class="tables">
    <table>
      <thead><tr><th>metric (ms)</th><th colspan="3">map: last / p50 / p95</th><th colspan="3">dp: last / p50 / p95</th></tr></thead>
      <tbody>
        {#key statsTick}
          {#each METRICS as m (m)}
            <tr><td>{m}</td>
              {#each ["map", "dp"] as Id[] as id (id)}
                {@const s = stats[id][m]}
                <td>{fmtMs(s.last)}</td><td>{fmtMs(s.q(50))}</td><td>{fmtMs(s.q(95))}</td>
              {/each}
            </tr>
          {/each}
        {/key}
      </tbody>
    </table>
    {#if bench}
      <table>
        <thead><tr><th>benchmark (map view)</th><th>value</th></tr></thead>
        <tbody>{#each Object.entries(bench) as [k, v] (k)}<tr><td>{k}</td><td>{typeof v === "number" ? fmtMs(v) : v}</td></tr>{/each}</tbody>
      </table>
    {/if}
    {#if checks.length}
      <table>
        <thead><tr><th>self-test</th><th>pixels</th><th>bad</th><th>±1 index</th><th>edge-skipped</th><th>outside≠clear</th></tr></thead>
        <tbody>{#each checks as c, i (i)}<tr class:fail={c.bad || c.outside}><td>{c.view}: {c.label}</td><td>{c.n}</td><td>{c.bad}</td><td>{c.off1}</td><td>{c.edge}</td><td>{c.outside}</td></tr>{/each}</tbody>
      </table>
    {/if}
  </div>
</main>

<style>
  :global(body) { margin: 0; background: #0f1013; color: #d8dae0; font: 13px/1.4 system-ui, sans-serif; }
  main { padding: 10px 14px; }
  header { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 8px; }
  h1 { font-size: 15px; margin: 0; }
  .muted { color: #8a8f99; font-size: 12px; }
  .views { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; }
  section { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
  .bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .viewbox { height: min(62vh, 640px); border-radius: 4px; overflow: hidden; }
  .viewbox.small { height: 160px; }
  .readout { font: 12px ui-monospace, Menlo, monospace; white-space: pre; }
  label { display: inline-flex; gap: 4px; align-items: center; }
  input[type="number"] { width: 80px; }
  select, input, button { background: #1b1d22; color: inherit; border: 1px solid #333842; border-radius: 4px; padding: 2px 6px; font: inherit; }
  button { cursor: pointer; }
  .tables { display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px; align-items: flex-start; }
  table { border-collapse: collapse; font: 12px ui-monospace, Menlo, monospace; }
  th, td { padding: 2px 8px; text-align: right; border-bottom: 1px solid #23262d; }
  th:first-child, td:first-child { text-align: left; }
  tr.fail td { color: #ff6b6b; }
</style>
