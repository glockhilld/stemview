# stemview

A live browser viewer for 4D-STEM data, sparse or dense.

> **Set up with an AI agent.** Paste this into Claude Code, Codex, Cursor or any agent with a shell, with the
> path to your data filled in. It installs stemview, writes a config for your data, checks it and starts the viewer:
>
> ```text
> Read https://raw.githubusercontent.com/glockhilld/stemview/main/AGENT_SETUP.md and follow it to install stemview and set it up for my 4D-STEM data at /path/to/my/data
> ```
>
> The instructions the agent follows are in [`AGENT_SETUP.md`](AGENT_SETUP.md); what it can do for you
> afterwards (patterns, virtual images and strain tables without a browser) is in [`AGENTS.md`](AGENTS.md).

stemview reads 4D-STEM scans stored in the sparse **raw_csr** format (as written by LiberTEM-compatible
converters), in dense **HDF5 / EMD** files or in flat **NPY, EMPAD, Merlin MIB** and raw binary files directly from
disk and lets you explore them in a web browser:

- hover over a real-space map to see the diffraction pattern (DP) at that scan position, live;
- drag a region of interest (ROI) to see the summed DP of that region;
- draw virtual detectors (ring, disk, rectangle, or the fitted Bragg spots) and watch the virtual image follow while
  you drag them; the exact image over the whole scan replaces the preview when you let go;
- map the centre of mass of the pattern (CoM / DPC), its direction, integral (iCoM: the phase of a thin specimen) and
  divergence (dCoM), with the rotation between detector and scan found from the data;
- start without any preparation: the mean pattern, the bright-field disk in it and BF / ABF / ADF / HAADF detectors
  come from the data;
- measure and compare: radial and line profiles, scale bars, lattice spacings, spectra of maps, a pinned pattern to
  subtract, the pattern of every position whose value on a map lies in a range, the maximum over all frames;
- overlay strain maps and spot-fit results (fitted disks, reference/model positions, displacement arrows)
  produced by your own analysis pipeline.

The layout follows the LiberTEM web GUI: a small Python server (tornado, REST + WebSocket) runs on the
machine that holds the data and reads it straight from disk (raw_csr via memory maps, HDF5 in tiles); the client is a single-page
application (Svelte, WebGL2) that the server ships and that runs in your local browser. The data never leaves
the server; you reach it through an SSH tunnel.

## Install

Requires Python 3.11 or newer. The wheels attached to the [releases](https://github.com/glockhilld/stemview/releases)
contain the built web client, so installing one needs nothing else:

```bash
uv tool install "stemview[hdf5] @ https://github.com/glockhilld/stemview/releases/download/v0.4.0/stemview-0.4.0-py3-none-any.whl"
```

(`[hdf5]` adds the HDF5 / EMD reader; with pip, the same requirement string in a virtual environment.)
Installing from a source checkout also builds the web client, which needs Node.js (npm) on the build machine:

```bash
# as a command-line tool (puts `stemview` on your PATH)
uv tool install .

# or, for development, in a project virtual environment
uv sync
npm --prefix frontend ci && npm --prefix frontend run build     # the web client, into src/stemview/web/
uv run stemview --help
```

Plain `pip install .` works as well. The HDF5 / EMD reader needs the optional `hdf5` extra (h5py):
`uv tool install '.[hdf5]'`, `pip install '.[hdf5]'` or `uv sync --extra hdf5`. To work on the client, run `npm --prefix frontend run dev` next to a
running `stemview serve`: the Vite dev server (http://localhost:5173) proxies the API to `STEMVIEW_URL`
(default `http://127.0.0.1:9123`). See [`docs/frontend.md`](docs/frontend.md).

## Run

On the machine that holds the data:

```bash
stemview serve scan.h5             # a data file: no config needed
stemview serve configs/            # every config (*.toml) in the directory, one dataset per file
```

`serve` accepts one or more data files (see [Opening data files](#opening-data-files)), configs or directories, of
which every config (`*.toml`) is loaded (in sorted order). A dataset whose config is invalid or whose data cannot be read is
reported (file, field, problem) and skipped, as is a second dataset with an id that is already taken; `serve`
fails only if no dataset loads.

```text
stemview serve CONFIG [CONFIG ...] [--source KEY=VALUE ...] [--host 127.0.0.1] [--port 9123] [--only ID ...] [--allow-host NAME ...]
               [--cache-size GB] [--cache-dir DIR]
               [--detach] [--replace] [--pid-file PATH] [--log-file PATH] [--start-timeout S] [--json]
stemview stop   [--port 9123 | --pid-file PATH] [--timeout S] [--json]
stemview status [--port 9123 | --pid-file PATH] [--json]
stemview init FILE [-o OUT.toml] [--source KEY=VALUE ...] [--force]
stemview info | schema | dp | layer | virtual | com | calibrate ...        # headless, JSON output: see below
stemview --version
```

| Option | Default | Meaning |
|---|---|---|
| `--source KEY=VALUE` | — | reader option for data files given instead of configs, e.g. `scan=256,256` (repeat for several) |
| `--host` | `127.0.0.1` | listen address; the default only accepts local connections |
| `--port` | `9123` | listen port |
| `--only ID ...` | all | load only these dataset ids (put it after the configs) |
| `--allow-host NAME ...` | — | further host names the server answers to (see below), e.g. the machine's name with `--host 0.0.0.0` |
| `--cache-size GB` | `2` | disk cache for finished virtual images (least recently used are dropped); `0` = off |
| `--cache-dir DIR` | `$XDG_CACHE_HOME/stemview/virtual` | cache location (default `~/.cache/stemview/virtual`) |
| `--detach` | off | run in the background, in its own session (it survives logging out or a dropped ssh connection); `serve` returns once the server listens, or exits with the reason it could not start |
| `--replace` | off | stop the server named by the pid file first, if it is running (a restart) |
| `--pid-file PATH` | `~/.local/state/stemview/stemview-PORT.pid` with `--detach` | written once the server listens, removed when it stops; also usable without `--detach` |
| `--log-file PATH` | `~/.local/state/stemview/stemview-PORT.log` | output of a `--detach` server (appended) |
| `--start-timeout S` | `300` | `--detach`: how long to wait for loading and listening |

`python -m stemview serve ...` is equivalent.

On a remote machine, start the server in the background and stop or check it later by its port (or the same
`--pid-file`):

```bash
stemview serve configs/ --port 9123 --detach              # or --detach --replace to restart it
stemview status --port 9123                               # exit 0 when running, 3 when not
stemview stop --port 9123                                 # SIGTERM, then SIGKILL after --timeout (10 s)
```

`stop` signals only a running stemview server; a pid file left by a crash or reboot is just removed
(`$XDG_STATE_HOME` moves the default directory).

From your own computer, open a tunnel and point the browser at it:

```bash
ssh -L 9123:127.0.0.1:9123 server
# then open http://localhost:9123/
```

Requests are answered only if their `Host` header names the server: `localhost`, `127.0.0.1`, `[::1]`, the
`--host` address (unless it is `0.0.0.0` / `::`) or an `--allow-host` name, any port; everything else gets 403.
This stops DNS-rebinding pages, which reach the server under their own host name. In addition the WebSocket
only accepts pages served by the server itself (same origin), the desktop app (`tauri://localhost`,
`http://tauri.localhost`, `https://tauri.localhost`) and clients that send no `Origin` (scripts). There is no authentication: anyone who
can open a connection to the port (e.g. other users on the server when it listens on all interfaces) can
read the data.

## Headless use (scripts and AI agents)

Everything the browser shows is also available without a server or a browser. Each command prints one JSON
object on stdout (logs go to stderr) and can write the image as float32 `.npy` or as a `.png` to look at:

```bash
stemview info configs/scan1.toml                      # validate; shape, detector, calibration, layers, presets
stemview schema                                       # JSON Schema of the config format and plugin options
stemview dp configs/scan1.toml --y 50 --x 500 -o dp.png             # one pattern (add --h / --w for an ROI sum)
stemview dp configs/scan1.toml --where exx 1 3 -o grains.npy         # sum over the positions with 1 <= exx <= 3 (%)
stemview dp configs/scan1.toml --max -o max.png                     # largest value of any frame, pixel by pixel
stemview layer configs/scan1.toml exx -o exx.npy                    # a real-space map (--fft: its spectrum)
stemview virtual configs/scan1.toml --det '{"kind": "ring", "r0": 40, "r1": 90}' -o adf.png
stemview com configs/scan1.toml --map icom --rotation auto -o icom.png        # x, y, magnitude, direction, icom, dcom
stemview calibrate configs/scan1.toml                 # mean pattern, bright-field disk (centre, radius)
stemview calibrate configs/scan1.toml --semi-angle 21 --ht 200 --rotation auto --write      # into its [calib] table
```

`dp` also returns the plugins' tables for that pixel or region (strain, spot fits). `--det` takes the detector
objects of the [protocol](docs/protocol-v1.md) or the name of a preset (a plugin's, or `BF`, `ABF`, `ADF`, `HAADF`,
`total`), up to 8 per call; virtual images
share the disk cache with `serve`. Errors exit with 1 and print `{"ok": false, "error": "..."}`. `serve --detach`,
`status` and `stop` take `--json`. The same functions are importable from `stemview.headless`.
[`AGENTS.md`](AGENTS.md) is the guide for AI agents (recipes, coordinate and unit rules, development notes).

## Features

| Area | Interaction |
|---|---|
| Real-space map | Choose a layer: εxx / εyy / εxy / rotation, σ, mean spot residual, net counts of each spot, extra maps from the config (e.g. total counts, virtual ADF), virtual detector results |
| | Hover = live DP at that position; click to lock, arrow keys move the locked position (Shift ×10), Esc unlocks |
| | ROI mode: drag a rectangle = sum of all DPs inside it, or type y0 / x0 / h / w. With *fixed size* the ROI keeps its size and follows the cursor (hover = live sum, click = lock/unlock, drag = move, arrow keys move) |
| | *Range* mode: drag two limits on the histogram of the map = the summed DP of every position between them (shown on the map) |
| | *FFT* (`s`) shows the spectrum of the map; the readout gives frequency and period |
| | Mouse wheel zooms, right-drag / Shift-drag pans, double-click resets the view (WebGL2: contrast and colormap changes are instant) |
| Diffraction pattern | Source: aligned sum of all poses / a single pose / PACBED of the whole scan / *maximum of frames* (of the ROI or the whole scan, raw values: weak spots of a few grains); Laplacian inpainting on/off; log / sqrt / linear scale; min/max percentile contrast, or limits dragged on the histogram, which then hold for every pattern. Zoomed out, a screen pixel shows the largest value under it (*max* in the corner) |
| | Overlays from analysis plugins, one toggle per group. With `spot_strain`: fitted disks (green = used in the strain fit, grey dashed = not used), background annulus, reference position + (p_ref + descan), model position × (from the local deformation at that pixel), displacement arrows (magnified by the *vectors ×* factor), spot labels, reference spots. Core: DP centre, detector mask, k axes |
| | Hover readout of k = (kx, ky), \|k\| and azimuth relative to the DP centre (kx to the right, ky down); k unit switchable between px, mrad and 1/nm (1/nm and mrad both available when `[calib]` gives `ht_kv`; used for the k axes, info tables and detector parameters); optional k axes with ticks |
| | Hovering a plugin primitive (e.g. a spot) highlights its row in the info table and vice versa |
| Virtual detector | ring / disk / rect (drawn on the DP) or a preset: BF / ABF / ADF / HAADF / total from the fitted bright-field disk, or a plugin's (`spot_strain`: *strain spots*, the disks used in the strain fit). The map follows the detector while it is dragged (a coarse *preview*; sparse and uncompressed data), then the full image is computed, streamed block by block. The next detector replaces it unless you press **keep**, which adds it to the layer list; the × next to the list removes it |
| | The ring can be limited to angles (a segment); shapes can be added to and subtracted from each other (slider button) |
| Compare | *pin DP* (`b`) keeps a pattern as B; `v` switches between A, B and A − B (per frame) |
| Profile | Radial (its two marks are the radii of the ring: drag them) or along a line drawn on the DP or the map, averaged over a width. The line gives length, angle and, on the DP, the spacing d; typing its true length calibrates |
| Centre of mass | *CoM x / y*, *\|CoM\|*, *direction*, *iCoM*, *dCoM* next to the detector tools: the first map takes one pass over the data, every other one (rotation, flip, drift, high-pass) is made from it in milliseconds, also while a slider moves. The region is 1.3 × the bright-field disk, or the detector drawn; single hot and dead pixels are left out and counted |
| Calibration | The target button puts a circle on the bright-field disk: drag it there, type the convergence semi-angle, and k is in mrad (with the voltage also in 1/nm). The values hold for the server session; *copy TOML* gives the `[calib]` table for the config |
| First look | A dataset without maps can be hovered at once and shows the bright-field image. The info panel says what the fit of the bright-field disk found, or why there is none (beam stop, no plateau, overlapping disks); it never changes the calibration |
| Info panel | Tables from analysis plugins. `spot_strain`: strain ± σ at the pixel, descan, per-spot net counts N, background, displacement from the reference, fit residual (> 2 px highlighted); for an ROI, mean ± standard deviation of the strain over its fitted pixels |
| URL | The view state is kept in the URL hash: `#ds=scan1&layer=rot&y=50&x=500` opens dataset `scan1` with that pixel locked; add `&h=20&w=30` to restore a locked ROI, `&k=1/nm` for the k unit. Detector, CoM map, displays and DP source are in it as well, where they differ from the defaults |
| Windows | The window button next to the dataset menu opens a dataset in a new browser tab, or in a new window of the desktop app; the page title names the dataset |
| Export | The download button of each panel copies the command that computes the same without a browser, or saves the map or DP as PNG with the displayed colormap and contrast (the whole image or the zoomed-in part, 1–8 output pixels per image pixel, with or without overlays and a colorbar; dataset, selection, display and calibration are stored in the PNG as JSON text `stemview`, e.g. `json.loads(PIL.Image.open(f).text["stemview"])`), or the values themselves as float32 `.npy` (`numpy.load`). File names say what is shown, e.g. `scan1_dp_y100-139_x300-359_pose2.png` |
| Layout | Three columns with draggable dividers (sizes remembered), dark and light theme (`t`), help with every shortcut (`?`), performance panel with live timings (`p`). Other keys: `r` point / ROI mode, `k` k axes, `m` mask, `f` fit both views |
| Speed | Recently shown DPs are cached in the browser, and the neighbours of a locked pixel or ROI are fetched ahead, so stepping with the arrow keys is immediate; DPs are decoded in a background worker |

## Opening data files

Every command that takes a CONFIG also takes a data file:

| File | How it is recognised | Scan shape |
|---|---|---|
| HDF5 / EMD / HyperSpy (`.h5`, `.hdf5`, `.emd`, `.hspy`) | see [HDF5 / EMD files](#hdf5--emd-files-hdf5-reader); name a dataset inside with `scan.h5:/path` | 4D data has it; 3D stacks as below |
| `.npy` | 4D `(ny, nx, sy, sx)`, or a 3D stack `(frames, sy, sx)` | 4D data has it; 3D stacks as below |
| EMPAD `.raw` | size is a multiple of 130 × 128 float32 | the `.xml` of the acquisition next to it (also voltage and scan step), or `..._x256_y256.raw` |
| Merlin `.mib` | header; counting modes U08, U16, U32, one file per scan | the `.hdr` next to it |
| raw binary | describe it: `--source dtype=uint16 --source sig=256,256`, and `offset` / `gap` (bytes before the first frame / between frames) | as below |
| raw_csr descriptor | `.toml` with `filetype = "raw_csr"` | in the descriptor |

The scan shape of a stack of frames is taken from `--source scan=NY,NX`, then from the file, then from its name, else
a square is assumed. It has to agree with the number of frames: otherwise stemview refuses and lists shapes that would
fit, because a wrong shape shears the image without looking like an error. (With an explicit `scan`, a few frames after
the last row may be left over.) The header line says what the shape was taken from. `skip_frames` drops frames at the start, `flyback` at the end of every scan row. Pixel sizes and voltages stored with the data (HDF5, the EMPAD `.xml`)
are used where a config does not set them (marked *from the file*). The detector is shown as stored, without flips.

`stemview init scan.mib -o scan.toml` writes all of this as a config, the place to add a calibration, masks or maps.
Commented example: [`examples/frames.toml`](examples/frames.toml).

## Configuration

One dataset per TOML file (format v1). Commented examples: [`examples/scan1.toml`](examples/scan1.toml) (one
scan, all tables), [`examples/tilt_series.toml`](examples/tilt_series.toml) (several poses aligned and summed)
and [`examples/h5scan.toml`](examples/h5scan.toml) (HDF5 reader). Minimal config:

```toml
schema = 1
[source]
poses = ["scan1/raw_csr.toml"]
```

**Paths** are relative to the config file's directory. **Arrays** are referenced as `"file.npz:key"`,
`"file.npz:key[index]"`, `"file.npy"` or `"file.npy[index]"` (an `.npz` with a single array needs no key), or
written inline where that makes sense (`centre = [255.5, 256.5]`). Errors name the file and the field, e.g.
`scan1.toml: correction.mask: file not found: /data/scan1/prep.npz`.

| Key / table | Required | Meaning |
|---|---|---|
| `schema` | yes | `1` |
| `id` | no | Dataset id, used in URLs and API routes (default: the file name without `.toml`) |
| `name` | no | Label in the dataset menu (default: `id`) |
| `[source]` | yes | `reader` (default `"raw_csr"`; `"hdf5"` for HDF5 / EMD; `"frames"` for NPY, EMPAD, MIB, raw binary), `poses` (list of reader locations, one per pose: one entry = a single scan; several = poses of the same area that are aligned and summed on the fly). Every other key is an option of the reader, passed to each pose |
| `[align]` | no | Omit for a single pose. `scan_shifts`: per pose, integer `[dy, dx]` real-space registration, pose-k scan position = pose-0 scan position − `[dy, dx]` (the shift `np.roll` would apply to pose k to align it with pose 0). `dp_offsets`: per pose, integer `[oy, ox]` offset of the DP centre relative to pose 0, pose-k detector pixel `p` = pose-0 detector pixel `p − [oy, ox]`. Both default to zeros and may be array references. `grid`: `[y0, y1, x0, x1]`, the region shown, in pose-0 scan coordinates (default: the whole pose-0 scan); all maps must have the grid shape `(y1 − y0, x1 − x0)` |
| `[calib]` | no | `centre`: DP centre `(cy, cx)` in px (default: detector centre). `k_per_px`: detector pixel size (0 = uncalibrated, k in px only) in `k_unit` = `"mrad"` (default) or `"1/nm"`. `ht_kv`: accelerating voltage, converts between mrad and 1/nm with the relativistic electron wavelength (k = θ/λ). `scan_step`, `scan_unit` (default `"nm"`): real-space step `rotation_deg`, `flip`: from detector to scan axes, used by the centre-of-mass maps: `flip` mirrors the detector's y axis, then `rotation_deg` turns from x towards y (clockwise on the screen); omit = unknown, which the maps say |
| `[correction]` | no | `mask` (bool `(sy, sx)`: pixels to inpaint), `beam_stop` (bool, display only), `mask_idx` (flat indices of the masked pixels in the row order of `W`; default `np.flatnonzero(mask)`), `inpaint` (`scipy.sparse.save_npz` file with the operator `W`, shape `(len(mask_idx), sy·sx)`: `inpainted[mask_idx] = W @ dp`; without it inpainting is off and masked pixels are zeroed in virtual images), `pacbed` (one reference = summed DP in the pose-0 frame; a list = one per pose, each in its own detector frame, inpainted, shifted by `dp_offsets` and summed) |
| `[[layer]]` | no | Extra real-space map: `id`, `name`, `array` (2D, grid shape), `group` (default `images`), `cmap` (`gray`, `viridis`, `inferno`, `magma`, `RdBu_r`, `PiYG` or `hue` (cyclic); default `gray`), `symmetric` (colour range symmetric about zero, default `false`), `unit` |
| `[[plugin]]` | no | An analysis plugin: `type` (an installed plugin, see `GET /api/v1/info`), `id` (default: the type; unique per dataset) and the plugin's options. Built in, `type = "spot_strain"`: `spotfit` (`(ny·nx, K, ≥4)`, row-major over the grid: per position and spot `[y, x, N, bg, ...]` = fitted centre in px (pose-0 frame), net counts, background per pixel; NaN = no fit; enables spot overlays, spot table and a "net counts" layer per spot), `spot_ref` (`(K, 2)` reference positions, metadata), `strain` (`.npz`, see below), `spot_r` (disk radius in px, default 7), `annulus` (`[r_in, r_out]` in px, default `[9, 12]`) |

### Input formats

**raw_csr descriptor** (reader `raw_csr`, one per pose; the pose location is the descriptor). Data file paths
are resolved relative to the descriptor. Any detector size.

```toml
[params]
filetype = "raw_csr"
nav_shape = [512, 512]          # scan rows, columns
sig_shape = [512, 512]          # detector rows, columns

[raw_csr]
indptr_file = "indptr.raw"      # row pointer (nav_shape[0]·nav_shape[1] + 1 entries; a pointer that
indptr_dtype = "<i8"            # omits the leading 0, i.e. per-frame END offsets, is also accepted)
indices_file = "indices.raw"    # flat detector pixel index of every count
indices_dtype = "<u4"
data_file = "values.raw"        # counts
data_dtype = "<u2"
```

**strain `.npz`** (all maps have the grid shape):

| Array | Shape | Meaning |
|---|---|---|
| `exx`, `eyy`, `exy`, `rot` | `(ny, nx)` | strain components and rotation (fractions / rad; displayed ×100 in %) — required |
| `p_ref` | `(K, 2)` | reference spot positions `(y, x)` in px — required |
| `g_ref` | `(K, 2)` | reference g-vectors `(y, x)` in px, used for the model positions — required |
| `sig_exx`, `sig_eyy` | `(ny, nx)` | uncertainties (optional) |
| `use` | `(K_used,)` | indices of the spots used in the fit (optional) |
| `resid` | `(ny, nx, K_used)` | fit residual per used spot, px (optional) |
| `ty`, `tx` | `(ny, nx)` | descan (pattern shift) in px (optional) |

### HDF5 / EMD files (`hdf5` reader)

Dense 4D-STEM data in HDF5 is read by the `hdf5` reader (`stemview.readers.hdf5`), which needs the optional
extra (see [Install](#install)): `pip install '.[hdf5]'` (or `uv sync --extra hdf5`). Select it with `reader = "hdf5"` in
`[source]`; the options below go into the same table (see [`examples/h5scan.toml`](examples/h5scan.toml)).
From Python: `open_reader("hdf5", "scan.h5")` or `open_hdf5(...)`.

The location is `file.h5` or `file.h5:/internal/path`; the internal path may name the dataset or a group to
search in. Without one, the reader looks for, in this order:

1. an EMD array with 4D `data`: a group with `emd_group_type` = 1 (Berkeley EMD as written by py4DSTEM ≤ 0.13)
   or `"array"` (EMD 1.0 as written by emdfile / py4DSTEM ≥ 0.14, e.g. `/datacube_root/datacube`);
2. otherwise the single 4D numeric dataset in the file (plain HDF5, HyperSpy `.hspy`, LiberTEM-style files);
3. without 4D data, the single 3D numeric dataset: a stack of frames `(frames, sy, sx)`.

Several candidates (or none) is an error that lists the 4D datasets with shape and dtype.

| Option | Default | Meaning |
|---|---|---|
| `dataset` | — | internal path, instead of the `:/path` suffix |
| `axes` | from the file | on-disk axis order (scan rows/cols `ny nx`, detector rows/cols `sy sx`), any permutation, e.g. `"sy sx ny nx"` or `"nx ny sx sy"` (column-major writers). Without it, EMD dim names (`R_x`/`Rx` vs `Q_x`/`Qx`/`k_x`) decide whether scan or detector axes come first; a file without such names is read as `"ny nx sy sx"` |
| `scan`, `skip_frames`, `flyback` | — | 3D stacks only: scan shape `[ny, nx]`, frames dropped at the start / after every scan row ([rules](#opening-data-files)) |
| `chunk_mb` | `256` | memory budget per read in MiB (the raw tile plus its float32 copy for virtual images) |
| `mmap` | `true` | map uncompressed, unchunked data directly instead of reading it through HDF5 (10–60× faster); `false` for disks where memory mapping is slow, e.g. a spinning disk under Windows |
| `swmr` | `false` | open in SWMR read mode (a file that a SWMR writer is still appending to; the shape is read once) |

`reader.metadata` carries the layout (`format`, `dataset`, `axes`, `chunks`, `compression`) and whatever
calibration the file holds: per-axis `dims` (`name`, `units`, `origin`, `step`) from EMD dim vectors or HyperSpy
`axis-i` groups, and the scalar entries of a py4DSTEM `Calibration` (`Q_pixel_size`, `Q_pixel_units`,
`R_pixel_size`, …) under `calibration`. Its `calib` entry (pixel sizes in config units) is what a dataset uses where
its config says nothing.

Performance: uncompressed, unchunked data in the default axis order is memory-mapped and goes straight through
parallel kernels; it is the fastest layout, and the only HDF5 layout with live previews. Everything else is read in tiles that respect `chunk_mb` and, for chunked datasets, the chunk grid along
the scan axes, so each chunk is decompressed once per pass; the dataset gets a chunk cache of a few chunks, so
neighbouring single-frame reads hit the cache. Chunk shapes that keep a frame (or a short run of frames) per
chunk, e.g. `(1, 1, sy, sx)`, give the fastest single-frame reads. h5py runs every HDF5 call (reads and
decompression) behind one global lock, so reads from several threads (or poses) are serialised; only the numpy
work after a read (sums, `weights @ frames`) runs in parallel. On network file systems that reject HDF5 file
locks, set `HDF5_USE_FILE_LOCKING=FALSE`.

## How it works

- **Readers** (`stemview.readers`, entry points) give access to one acquisition: `sum_frames` (sum of the
  frames in a scan rectangle) and `virtual_rows` (K virtual detectors over a scan rectangle). Everything
  else is format-independent: the **stack** aligns the poses, the **correction** inpaints, the
  **calibration** converts pixels to k.
- **Single DP**: for every pose, the frame is read (raw_csr: one CSR row, typically a few thousand counts),
  inpainted in that pose's detector frame, moved into the pose-0 detector frame by its DP offset and added
  up. This takes 5–20 ms on the server; only the non-zero pixels are sent to the browser.
- **Virtual images**: inpainting is linear, `inpainted[mask] = W @ dp`, so a detector weight `m` becomes
  the effective weight `m_eff = m·valid + Wᵀ m[mask]`, and a virtual image of the *inpainted* data is
  computed in a single pass over the raw data (raw_csr: numba, parallel, releases the GIL; several
  detectors share one pass). For a pose with a DP offset the weight is first moved into that pose's detector
  frame, so the virtual image is exactly that of the DPs shown. Results are streamed to the browser in blocks
  of 16 scan rows; finished images are kept in the disk cache, so the same detector after a restart is
  served at once.
- **Centre of mass**: three virtual images in one pass (weights 1, y, x), then arithmetic. A plane is subtracted
  from the shifts (movement of the beam over the scan) before anything is derived from them. The rotation is the angle
  that leaves the least curl, in closed form for both mirror images; it cannot tell θ from θ + 180° (the sign of the
  potential), and a specimen with structure in one direction only does not tell the mirror image, which is then said.
  The integral is solved in a cosine series, so opposite edges of the scan do not affect each other.
- **Latest request wins**: at most one DP request per client is in flight, and a new virtual-image
  request cancels the running one.
- **Plugins** (`stemview.plugins`, entry points) turn results of an external analysis into real-space
  layers, overlay primitives (circle, marker, vector, label; grouped, with semantic styles and keys that link
  them to table rows) and info tables (key/value, columns) for a pixel or an ROI. The client knows nothing
  about strain: `spot_strain` is one such plugin. Writing one: [`docs/protocol-v1.md`](docs/protocol-v1.md#plugins-server-side).
- **Client** (`frontend/`, Svelte 5 + TypeScript, built into `src/stemview/web/`): each image view is a WebGL2
  float texture with the colormap and contrast as shader parameters, under a canvas for overlays; frames are
  decoded and histogrammed (for percentile contrast) in a Web Worker. Details: [`docs/frontend.md`](docs/frontend.md).
- **Protocol** (v1, [`docs/protocol-v1.md`](docs/protocol-v1.md)): REST under `/api/v1/` for server info,
  metadata, maps, the detector and static overlays; a WebSocket per dataset for DPs (with the plugins'
  result for that pixel or ROI) and virtual images (up to 8 detectors in one pass). Binary messages are
  `u32 header length | JSON header | padding to 4 bytes | payload`, compressed with permessage-deflate; clients
  may send `hello` to check the protocol version and to accept 16-bit DP values (used when the DP is exact in
  16 bits, i.e. without inpainting). Failed requests are answered with `{"op": "error", "rid", "message"}`.

### Package layout

| File | Purpose |
|---|---|
| `src/stemview/cli.py` | command-line interface (`serve`, `stop`, `status`, `init`; headless `info`, `schema`, `dp`, `layer`, `virtual`, `com`, `calibrate`) |
| `src/stemview/headless.py`, `render.py` | data access without a server (for scripts and AI agents); PNG output |
| `src/stemview/daemon.py` | background servers: `serve --detach`, `stop`, `status` (pid and log files) |
| `src/stemview/config.py` | config format v1 (pydantic models, array references) |
| `src/stemview/readers/` | `Reader` protocol and registry; `raw_csr.py`, `hdf5.py`, `frames.py` (dense frames in flat files), `formats.py` (their layouts, scan shape); `testing.py` (conformance check) |
| `src/stemview/core/` | `kernels.py` (every numba kernel), `stack.py` (multi-pose alignment), `correction.py` (mask / inpainting), `calibration.py` (centre, k units, electron wavelength), `cache.py` (virtual-image disk cache) |
| `src/stemview/data.py` | `Dataset`: readers + stack + correction + calibration + layers |
| `src/stemview/overview.py` | the first look: mean pattern, bright-field disk fit, detectors made from it, bad pixels |
| `src/stemview/com.py` | centre of mass: vector maps, iCoM, dCoM, rotation fit |
| `src/stemview/layers.py` | real-space layers (2D maps on the dataset grid) |
| `src/stemview/plugins/` | plugin interface and registry; `spot_strain.py` (spot-fit and strain results) |
| `src/stemview/overlay.py` | builders for overlay primitives and info tables |
| `src/stemview/server.py` | tornado routes and the WebSocket protocol |
| `src/stemview/detectors.py` | virtual detectors: JSON description to weights (shapes, ring segments, combinations) |
| `src/stemview/protocol.py` | wire-protocol version shared by server and client, JSON helper |
| `src/stemview/errors.py` | exceptions shared by the CLI, the config loader and the server |
| `frontend/` | web client sources (Svelte 5, TypeScript, Vite): `src/lib/` data layer, WebGL2 views, UI components, overlay drawing; `src/panels/`, `src/App.svelte` |
| `src/stemview/web/` | the built client (generated: `npm --prefix frontend run build`, or automatically when building a wheel) |
| `hatch_build.py` | build hook that builds the client into wheels and sdists |

## Desktop app (experimental)

[`desktop/`](desktop/) contains a Tauri v2 desktop shell for macOS and Linux. It takes care of the SSH
tunnel for you: you pick a connection from `~/.config/stemview/connections.toml`, and it opens the tunnel
with the system `ssh`, starts a local `stemview serve`, or uses a server that is already running. Once the
server answers, the app shows the server's own web UI in its window. The frontend is not bundled, so it
always matches the server version. Menu **Connection → Connections…** goes back to the list, and **Open
in Browser** opens the same server in your browser while the tunnel stays up. Closing the app stops the
tunnels and local servers. Remote servers keep running. See [`desktop/README.md`](desktop/README.md) for
the config format, how to build it and the security model.

## Status

stemview is pre-1.0: the config format, CLI and HTTP/WebSocket protocol may still change.

## License

MIT, see [LICENSE](LICENSE).
