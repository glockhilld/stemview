# stemview frontend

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
| `App.svelte`, `state.svelte.ts`, `panels/` | state and interaction: the real-space, diffraction and info panels |
| `measure.svelte.ts`, `lib/profile.ts`, `lib/fft.ts`, `lib/ui/Plot.svelte` | profiles, the pinned pattern, the spectrum of the map, positions picked by value; the curve plot that shows profiles and histograms |
| `calibration.svelte.ts` | the calibration circle on the DP, and the `[calib]` table to copy |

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
