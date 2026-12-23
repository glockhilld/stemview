# AGENTS.md

stemview: viewer for 4D-STEM data (sparse raw_csr, dense HDF5 / EMD, NPY, EMPAD, MIB, raw binary). Python server (tornado) + Svelte/WebGL2
browser client + headless CLI. AI agents are first-class users: every pattern, map and table of the browser is
reachable from the command line as JSON, `.npy` and `.png` (profiles and differences follow from the `.npy`). This file is the entry point for agents; `CLAUDE.md` imports it.
Not installed yet, or no config for the user's data: follow [`AGENT_SETUP.md`](AGENT_SETUP.md) first.

## 1. Using stemview as an agent (no browser, no server)

Every command below prints **exactly one JSON object on stdout**; logs and warnings go to stderr.

```bash
stemview info                      # version, protocol, installed readers / plugins
stemview info CONFIG ...           # + per dataset: id, shape [ny, nx], sig [sy, sx], calib, layers, presets
stemview info scan.h5              # CONFIG may be a data file everywhere; reader options: --source scan=256,256
stemview init scan.mib -o scan.toml    # write the config of a data file (then add calibration, masks, maps)
stemview schema                    # JSON Schema: config format v1, plugin options, detector kinds
stemview dp CONFIG [--y Y --x X [--h H --w W]] [--where LAYER LO HI] [--max] [--pose K ...] [--no-inpaint] [-o OUT.npy|OUT.png]
stemview layer CONFIG LAYER [-o OUT.npy|OUT.png]
stemview virtual CONFIG --det '{"kind": "ring", "r0": 40, "r1": 90}' [--det ...] [-o OUT.npy|OUT.png]
stemview com CONFIG [--map x|y|magnitude|direction|icom|dcom ...] [--rotation DEG|auto] [-o OUT.npy|OUT.png]
stemview calibrate CONFIG [--semi-angle MRAD] [--ht KV] [--rotation DEG|auto] [--write] [-o OUT.npy|OUT.png]
```

In a source checkout prefix with `uv run` (`uv run stemview info ...`).

Recipes:

| Goal | Command |
|---|---|
| Is this config valid? Why not? | `stemview info CONFIG` → `ok`, `errors` (each `file: field: problem`); exit 1 if any |
| Open a file without a config | `stemview info FILE` → `.datasets[0].shape`, `.sig`, `.scan_from` (check `assumed square` with the user), `.source.metadata` |
| "N frames, and nothing says how they form a scan" | pick one of the shapes in the message with the user: `--source scan=NY,NX`, `--source flyback=1` |
| Which keys may a config have? | `stemview schema` → `.config`, `.plugins.<type>`; commented examples in `examples/` |
| Look at a diffraction pattern | `stemview dp CONFIG --y 50 --x 500 -o dp.png`, then open `dp.png` |
| Sum of a region (ROI) | add `--h 20 --w 30` (rectangle from `(y, x)`); without `--y --x` the whole scan = PACBED |
| Pattern of the grains / phase with a given value | `stemview dp CONFIG --where exx 1 3 -o dp.npy` (positions with lo <= layer <= hi, in the unit of the layer: `info` → `.layers[].unit`) |
| Weak spots that few frames have | `stemview dp CONFIG --max -o max.png` (largest single-frame value per pixel, raw) |
| Periods in a map | `--fft` with `layer`, `virtual`, `com`; `.fft` has `zero`, `per_px`, `unit`, `.stats` is that of the spectrum |
| DPC signal of a segmented detector | `--det '{"kind": "combine", "parts": [{"det": {"kind": "ring", "r0": 5, "r1": 20, "a0": -45, "a1": 45}}, {"det": {"kind": "ring", "r0": 5, "r1": 20, "a0": 135, "a1": 225}, "weight": -1}]}'` |
| Numbers, not pictures | `-o out.npy` (float32, `numpy.load`); the JSON always has `stats` (min, max, mean, sum, nan) |
| Strain / spot-fit values at a pixel | `stemview dp ...` → `.result.tables` (same tables as the info panel) |
| Virtual BF / ADF image | `stemview virtual CONFIG --det '{"kind": "disk", "r1": 10}' -o bf.png` |
| Bright-field disk: centre, radius | `stemview calibrate CONFIG` → `.fit` (`ok: false` + `reason` when there is none; nothing is changed) |
| Calibrate a config | `stemview calibrate CONFIG --semi-angle 21 --ht 200` → `.set` = what would change; add `--write` once the user agrees (comments stay) |
| CoM / DPC, iCoM, dCoM | `stemview com CONFIG --map icom --map x -o com.npy`; `.display[]` has the unit per map, `.com.bad` the pixels left out |
| Rotation between detector and scan | `.com.fit` of `stemview com` (`ok`, `rotation_deg`, `flip`: null = cannot be told); 180° more fits as well: ask the user which sign is right (atoms bright in the iCoM) |
| BF / ABF / ADF / HAADF without radii | `--det BF` ... (from that fit), `--det total` (all counts) |
| A plugin's detector preset | `--det "strain spots"` (names: `.datasets[].detectors[].name` of `info`) |
| A map from the config or a plugin | `stemview layer CONFIG exx -o exx.png` (ids: `.datasets[].layers[].id`) |
| Start / check / stop the web server | `stemview serve CONFIG --detach --json`, `stemview status --json`, `stemview stop --json` |

Rules that prevent wrong answers:

- **Coordinates**: grid `(y, x)` = scan row, column, 0-based; `shape = [ny, nx]`. Detector `(y, x)` in px with
  integer values at pixel centres; detectors default to `calib.centre`. Rectangles are end-exclusive.
  Out-of-range requests are errors (the WebSocket clips instead).
- **Units**: detector lengths are px. `n` px = `n * calib.mrad_per_px` mrad = `n * calib.inv_nm_per_px` 1/nm;
  a factor of 0 means "not calibrated", not zero. `calib.source` says where a value comes from (`config`, `file`).
- **CoM needs the rotation**: without `calib.rotation_deg` (or `--rotation`) x, y, direction, iCoM and dCoM are in
  detector axes, and their names say "rotation not calibrated". x points right, y down. NaN = empty frame, or in
  `direction` a shift below the noise.
- **PNG is for looking, `.npy` for values.** PNGs are contrast-stretched (`render.lo`, `render.hi` in the JSON,
  after `--scale`; a list when several PNGs are written), small images are enlarged (`render.zoom`), NaN is magenta. Defaults: `dp` sqrt scale, gray;
  layers their own colormap. Options: `--scale linear|sqrt|log`, `--percentile LO HI`, `--cmap`, `--zoom N`.
- **Several detectors**: one pass over the data (max 8). `.npy` → one `(K, ny, nx)` stack; `.png` → `OUT_0.png`, ...
- **Several datasets in CONFIG** (a directory): add `--dataset ID`.
- **Paths in configs** are relative to the TOML file, not the working directory.
- **Cost**: `dp` is milliseconds to seconds (a large ROI reads every frame in it). `virtual` reads the whole
  scan: seconds to minutes; results are cached on disk (`cached: true` in the JSON; `--no-cache` to bypass).
- **Errors**: exit 1, `{"ok": false, "error": "..."}` on stdout and `stemview: error: ...` on stderr.
  Exit 2 = bad arguments (argparse text on stderr, nothing on stdout). `status`: 0 running, 3 not running.

From Python (same functions the CLI calls; every `info` is plain JSON):

```python
from stemview.headless import open_dataset, dp, layer, virtual, save
ds = open_dataset("configs/scan1.toml")
img, info = dp(ds, y=50, x=500, h=1, w=1)                # (sy, sx) float32
img, info = dp(ds, where=my_bool_map)                    # the positions marked in a (ny, nx) map
vimg, info = virtual(ds, [{"kind": "ring", "r0": 40, "r1": 90}])   # (K, ny, nx) float32
save("adf.png", vimg[0], scale="linear")
```

A running server speaks REST + WebSocket ([`docs/protocol-v1.md`](docs/protocol-v1.md)); prefer the CLI unless
you need the server's session state. The server has **no authentication** and listens on localhost by default:
do not start it with `--host 0.0.0.0` unless the user asks.

## 2. Working on the code

```bash
uv sync                                         # Python env (dev group: pytest, h5py)
uv run pytest -q                                # ~500 tests, ~15 s; all synthetic data, no fixtures to download
uv run pytest -q tests/test_headless.py         # one file
npm --prefix frontend ci                        # client deps (only for frontend work or the browser UI)
npm --prefix frontend test                      # vitest
npm --prefix frontend run check                 # svelte-check (types)
npm --prefix frontend run build                 # -> src/stemview/web/ (gitignored; needed for the browser UI only)
(cd desktop/src-tauri && cargo test)            # desktop shell
```

No linter is configured; match the surrounding style (line length ≤ 120, compact, comments say *why*).

### Map

| Path | What |
|---|---|
| `src/stemview/cli.py` | argparse CLI; heavy imports are deferred so `--help` / `--version` stay fast |
| `src/stemview/headless.py`, `render.py` | agent / script API behind `info`, `schema`, `dp`, `layer`, `virtual`, `com`, `calibrate`; PNG writer (numpy + zlib) |
| `src/stemview/config.py` | config format v1 (pydantic), array references, TOML writer |
| `src/stemview/data.py` | `Dataset` = readers + `core/` stack, correction, calibration + layers + plugins |
| `src/stemview/overview.py` | mean pattern, bright-field disk fit, presets (`Dataset.overview()`, computed on first use) |
| `src/stemview/com.py` | centre of mass: sums -> vector maps, iCoM, dCoM, rotation fit (`Dataset.com()` reads and keeps the sums) |
| `src/stemview/readers/` | `Reader` protocol, `raw_csr.py`, `hdf5.py`, `frames.py` (dense flat files, mapped), `formats.py` (NPY, EMPAD, MIB, raw: layouts and scan shape); registry via entry points `stemview.readers` |
| `src/stemview/plugins/` | plugin interface, `spot_strain.py`; entry points `stemview.plugins` |
| `src/stemview/core/kernels.py` | every numba kernel, and the lock they must be called with |
| `src/stemview/detectors.py` | virtual detectors: description -> weights (`normalize_detector`, `detector_weight`) |
| `src/stemview/server.py` | tornado routes, WebSocket protocol |
| `src/stemview/daemon.py` | `serve --detach`, `stop`, `status` (pid / log files) |
| `frontend/` | Svelte 5 + TS client ([`docs/frontend.md`](docs/frontend.md)) |
| `desktop/` | Tauri v2 shell ([`desktop/README.md`](desktop/README.md)) |
| `tests/` | `conftest.py` (512×512 synthetic stack + numpy references), `helpers.py` (small raw_csr writers) |

### Invariants

- **Agent surface is a contract.** Headless commands print one JSON object on stdout and nothing else; errors
  are `ConfigError` with a one-line `file: field: problem` message. Never print progress to stdout. A feature
  added to the browser client that shows data should be reachable through `headless.py` as well.
- **JSON has no NaN**: pass results through `protocol.jsonable` (non-finite → `null`).
- **One implementation per concept.** Detector geometry lives in `detectors.py`, numba kernels in
  `core/kernels.py`; the
  client's colormap names are `config.CMAPS` / `render.CMAPS`. Do not fork them.
- **numba**: never compile one function both serial and `parallel` with `cache=True` (the disk cache does not tell
  them apart), and never pass a non-native array to a kernel (it may be read unswapped without an error).
- **Performance**: compare `uv run python tools/bench.py --old OTHER_CHECKOUT` before and after touching a data path.
- **`Dataset.meta()` never reads data**: listing datasets must stay instant. What needs data goes into `overview()`.
- **Guesses are shown**: a scan shape, a calibration or a disk that was inferred says so in `meta()` / the JSON, and what
  does not fit is an error with suggestions, never a silent default.
- **One pass, then arithmetic**: what is linear in the pattern is a set of weights through `Stack.virtual` (mask,
  inpainting, poses, cancel and cache come with it); what is derived from the sums has parameters, never a new pass.
- **Previews are never results**: not cached, not kept, not exported, not in the CLI.
- **Wire protocol** changes need `docs/protocol-v1.md`, `frontend/src/lib/protocol.ts` and `tests/test_protocol_v1.py`
  together; incompatible ones bump `PROTOCOL` (`src/stemview/protocol.py`).
- **Tests compare against independent numpy references** (exact equality where counts are integers). Keep new
  data paths bit-exact with `Dataset.dp` / `Dataset.virtual`.
- **Version** lives in five places that must agree: `pyproject.toml`, `src/stemview/__init__.py`,
  `frontend/package.json` (+ lock), `uv.lock`, the examples in `docs/protocol-v1.md`.
- **Release** = tag `vX.Y.Z` + GitHub release with the wheel and sdist from `uv build` attached. The wheel URL
  in `AGENT_SETUP.md` and the README's Install section names the version: update both in the release commit.
- What the client can compute from images it has (profiles, histograms, spectra, differences) needs no request. The
  spectrum exists on both sides (`render.spectrum`, `frontend/src/lib/fft.ts`): keep them equal; the rest scripts take
  from the `.npy`.
- New reader / plugin: implement the protocol in `readers/base.py` / `plugins/base.py`, register the entry point
  in `pyproject.toml`, run `uv sync` (entry points are read from the installed metadata), check a reader with
  `stemview.readers.testing`.
- `src/stemview/web/`, `dist/`, `frontend/node_modules/` are build output: never edit or commit.
