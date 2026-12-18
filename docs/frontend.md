# stemview frontend (M3)

Svelte 5 + TypeScript + Vite in `frontend/`. `npm run build` writes static files to `src/stemview/web/`
(gitignored); the Python server serves `web/index.html` at `/` and `web/assets/` at `/assets/`. Wheels are
built with the frontend (hatch build hook `hatch_build.py`), so users never need Node.

```
npm --prefix frontend install
npm --prefix frontend run dev        # http://localhost:5173, API proxied to STEMVIEW_URL (default :9123)
npm --prefix frontend run build      # -> src/stemview/web/
npm --prefix frontend test           # vitest (pure logic)
npm --prefix frontend run check      # svelte-check (types)
```

## Architecture

| Module | Role |
|---|---|
| `lib/protocol.ts` | wire types of protocol v1 (docs/protocol-v1.md) |
| `lib/contracts.ts` | interfaces between the modules below |
| `lib/api.ts`, `lib/socket.ts`, `lib/decode.worker.ts` | REST; one WebSocket per dataset with hello, latest-wins DP requests, an LRU DP cache, prefetch, virtual images; frames unpacked, made dense and histogrammed in a Worker (transferables) |
| `lib/histogram.ts` | histogram + percentile (contrast from histograms, no sampling and sorting) |
| `lib/units.ts`, `lib/hash.ts`, `lib/perf.ts` | k units and formatting; URL hash state; performance metrics |
| `lib/gl/` | `ImageView.svelte`: WebGL2 image (R32F texture uploaded once, 256x1 colormap texture, vmin / vmax / scale as uniforms, NEAREST sampling) under a Canvas2D overlay with the same zoom / pan transform; `Colorbar.svelte`; `colormaps.ts` |
| `lib/overlay/draw.ts` | Canvas2D drawing of plugin primitives, DP centre, k axes, detectors, mask, selections; hit testing |
| `lib/ui/` | design tokens (dark / light), layout with draggable splitters, toolbar groups and popovers, `InfoTables.svelte`, help panel, status pill, perf panel; `shortcuts.ts` |
| `App.svelte`, `panels/` | state and interaction: the real-space, diffraction and info panels |

## Feature parity checklist (M2 client → M3)

Every item had to work before the old client (`src/stemview/static/`) was deleted (done at the end of M3, with the unversioned M1 routes). Verified 2026-11-25 in the
browser against a remote server with real data (single- and multi-pose sparse scans) and a local server with synthetic datasets (no layers /
no plugins / uncalibrated; 2 poses with 1/nm + kV; layers without plugins), plus `src/state.test.ts`.

- [x] Header: dataset select, dataset summary (scan, poses, k calibration, kV, centre), status pill (connecting / live / retrying / protocol mismatch with message, server version in tooltip)
  — mismatch checked against a fake protocol-2 server (no retry); a request error shows `error: …` until the next answer or status change
- [x] Map: layer select grouped by layer group; colormap; display range min / max inputs; auto (server 0.5–99.5 % range); symmetric layers get a symmetric range; per-layer display settings kept while switching layers; colorbar with limits and unit
  — colormap, min / max and auto sit in the map display popover (its trigger shows cmap · range)
- [x] Map readout: grid (y, x), pose-0 scan coordinate, value with unit
- [x] Point mode: hover = live DP; click = lock / unlock; arrow keys move the locked pixel (Shift ×10); Esc unlocks
  — leaving the map (unlocked) also clears the hover cross (M2 kept it, and re-entering on the same pixel then
  showed no DP)
- [x] ROI mode: drag a rectangle = summed DP; y0 / x0 / h / w inputs (two-way); fixed size: ROI follows the cursor (hover = live sum), click = lock / unlock, drag = move, arrows move (Shift ×10)
- [x] Selection drawn on the map (pixel cross / rectangle; locked vs hover style)
- [x] DP: source (aligned sum / single pose / PACBED of the whole scan); inpaint toggle; scale log / sqrt / linear; colormap; min % (percentile of all pixels, zeros included) and max % (percentile of non-zero pixels)
  — scale, colormap and min / max % in the DP display popover; inpaint is disabled for datasets without an
  inpainting matrix (`meta.inpaint` false)
- [x] DP overlays: DP centre cross; one toggle per `overlay_groups` entry (default from `visible`); static overlay + `result.prims`; vector scale input (0 hides vectors); mask toggle; k axes toggle
  — group toggles and the vector scale in the overlays popover
- [x] k unit select (px, mrad, 1/nm when available; default mrad); used by readout, k axes, detector text, `"k"` table values; kept in the URL
- [x] DP readout: k (kx, ky), |k|, φ, detector (y, x), value; `<key_label> <key>` of the hovered keyed primitive
- [x] Key hover both ways: DP primitive ↔ table row
- [x] Info panel: position (grid, pose-0 scan / ROI extent, frames, counts, server ms, locked); `result.tables` (kv and grid tables, notes, warn, muted); "ROI: values per pixel only" when the dataset has plugins and `result` is null
- [x] Virtual detector: off / ring / disk / rect drawn on the DP + one button per `detectors` preset; parameter text in the k unit; compute → streamed progress on the map (progress bar), final image added as a layer and selected; a new request cancels the old one; errors shown
  — the (selected) preset is a segment next to ring / disk / rect; with more than one preset a popover lists one
  button each. At 1280 px the parameter text may be cut: the full line (detector, job status) is also in the DP
  readout line whenever the pointer is not reading k there. New: cancel button while running; a failed /
  cancelled job returns the map to the layer shown before; the live image is selectable in the layer select
- [x] URL hash: ds, layer, k, y, x, h, w restored on load (ROI when h·w > 1, locked)
  — session (virtual) layers are not written to the hash, as in M2
- [x] Dataset switch: no stale frames, layers or overlays from the previous dataset
- [x] Datasets without layers / without plugins / without calibration work
- [x] Zoom (wheel at cursor), pan (right / middle drag, Shift+drag), double click = fit, on both views

## New in M3

- [x] WebGL2 rendering; decode and histograms in a Worker; contrast from histograms
- [x] Client LRU cache of recent DPs (rect + poses + inpaint); prefetch of the arrow-key neighbours of a locked pixel / ROI
- [x] Three columns with draggable splitters (sizes kept in localStorage); toolbars grouped, rarely used items in popovers so toolbars never wrap
  — no toolbar overflows at 1280 px (checked with the longest texts: 5-pose source, preset + running job)
- [x] shadcn-like look (CSS design tokens), dark and light theme (system default, toggle kept in localStorage)
- [x] Shortcuts in one table (`src/keys.ts`); help panel (`?`) generated from it
  — arrows / Shift+arrows, Esc, `r` point / ROI, `k` k axes, `m` mask, `f` fit both views, `?` help, `p` perf, `t` theme
- [x] Debug panel (toggle with a shortcut) with the metrics below, live

## Performance targets (client side, network and server time recorded separately)

| Metric | Target | Measured (production build, 1024×768 maps, 512×512 DPs) |
|---|---|---|
| hover → DP on screen (`dp.client`) | < 8 ms | p50 0.8, p95 3.7 ms (cache hits ~0.9 ms, network frames 2.7 ms incl. worker decode) |
| contrast / colormap change (`display.update`) | < 4 ms, within one frame | p50 0.4, p95 0.7 ms |
| switch to a cached 1000×1000 layer (`layer.switch`) | < 30 ms | p50 0.4, p95 1.1 ms (CPU side; the GPU upload is asynchronous) |
| zoom / pan (`frame`) | steady 60 fps | 60 fps on both views (interval p50 16.6–16.7, p95 ≤ 18.6 ms; draw 0.1–0.2 ms), headless Chrome with GPU |

How they are measured: an input's result is drawn inside its handler (`flushSync()` + `ImageView.flush()`), so
`display.update` and `layer.switch` are input → drawn. `dp.client` = (hover → request) + (frame received →
drawn), decode in the worker included; the info panel is updated right after the DP is drawn. `frame` = interval
between drawn zoom / pan frames (a hidden or background tab throttles animation frames, so measure it in a
visible window).
