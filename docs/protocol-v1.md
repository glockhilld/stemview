# stemview protocol v1

Server and client talk over REST (JSON metadata, float32 images) and one WebSocket per open dataset (binary
frames). `PROTOCOL = 1` (`stemview.protocol.PROTOCOL`).

Every route answers 403 unless the `Host` header names this server (loopback names, the `--host` address,
`--allow-host` names). The WebSocket also checks `Origin` (same origin, the Tauri shell, or none).

## Coordinates and units

* **Grid** `(gy, gx)`: dataset scan positions, `shape = [ny, nx]`. `grid = [y0, y1, x0, x1]` is the grid in pose-0
  scan coordinates.
* **Detector** `(y, x)`: frame-0 detector pixels, `sig = [sy, sx]`; pixel `(i, j)` covers `[i, i+1) × [j, j+1)`,
  so its centre is at `(i + 0.5, j + 0.5)` on the canvas. Overlay primitives and virtual detectors use detector
  pixel coordinates with integer values at pixel centres (the client adds 0.5 when drawing).
* **k**: measured from `calib.centre`, kx along detector columns, ky along rows. A length of `n` detector px is
  `n * calib.mrad_per_px` mrad or `n * calib.inv_nm_per_px` 1/nm (0 = not available).
* **Unit `"k"`** in info tables: the value is a reciprocal-space length in detector px; the client converts it to
  the k unit the user picked (px, mrad, 1/nm) and prints that unit. Every other unit string is printed as is.

## REST

| Route | Returns |
|---|---|
| `GET /api/v1/info` | `{"name": "stemview", "version": "0.6.0", "protocol": 1, "readers": [...], "plugins": [...]}` (installed reader and plugin type names, sorted) |
| `GET /api/v1/datasets/` | `[meta, ...]` (below) |
| `GET /api/v1/datasets/{id}/layers/{layer}` | float32 little-endian image, headers `X-Shape: [ny, nx]`, `X-Range: [lo, hi]` (0.5 / 99.5 percentile of finite values) |
| `GET /api/v1/datasets/{id}/detector` | float32 mean pattern (`sy*sx`; a sum) followed by uint8 mask codes (`sy*sx`; 0 none, 1 inpainted, 2 beam stop), headers `X-Frames`, `X-Fit`, `X-Detectors` (below). The first request may read data |
| `GET /api/v1/datasets/{id}/overlay` | `[prim, ...]`: static overlay primitives of all plugins |
| `WS  /api/v1/datasets/{id}/ws` | see below |

A trailing slash is accepted on every v1 route.

### Mean pattern and bright-field disk

The body of `/detector` is the configured `correction.pacbed`, or else the sum of the scan (up to 1 GB of data), or of
evenly spaced frames of a larger one. Its headers are JSON:

* `X-Frames`: `[frames summed, frames in the scan]` (all poses), `null` for a configured pattern.
* `X-Fit`: `{"ok": true, "centre": [cy, cx], "radius": R, "radius_area", "edge"}` in detector px, or `{"ok": false,
  "reason": "...", ...}`. The centre is `calib.centre` where the config sets it. A fit never changes the calibration.
* `X-Detectors`: presets `[{"name", "det"}]`: `BF`, `ABF`, `ADF`, `HAADF` (as far as they fit on the detector) when
  there is a disk, and always `total`. They are not part of the dataset meta, which never reads data.

### Dataset meta

```json
{
  "id": "tilt_series", "name": "Tilt series · 5 poses merged",
  "shape": [ny, nx], "grid": [y0, y1, x0, x1], "sig": [sy, sx], "n_poses": 5, "inpaint": true,
  "calib": {"centre": [cy, cx], "k_per_px": 0.44, "k_unit": "mrad", "ht_kv": 200.0,
            "mrad_per_px": 0.44, "inv_nm_per_px": 0.1754, "scan_step": 0.5, "scan_unit": "nm",
            "rotation_deg": 12.5, "flip": false,
            "source": {"centre": "config", "k_per_px": "config", "ht_kv": "config", "scan_step": "file",
                       "rotation_deg": "session", "flip": null}},
  "layers": [{"id": "exx", "name": "εxx", "group": "strain", "cmap": "RdBu_r", "symmetric": true, "unit": "%"}],
  "overlay_groups": [{"id": "fitted disks", "visible": true}, {"id": "bg annulus", "visible": false}],
  "detectors": [{"name": "strain spots", "det": {"kind": "spots", "points": [[y, x], ...], "r": 7}}],
  "plugins": [{"id": "spot_strain", "type": "spot_strain"}],
  "preview": true, "scan_from": null
}
```

* `ht_kv` is `null` when unknown; `mrad_per_px` / `inv_nm_per_px` are 0 when not available.
* `overlay_groups`: every group a plugin may emit (static or per point), in plugin order, with its default
  visibility. The client makes one toggle per group; a primitive whose group is not listed is shown.
* `detectors`: virtual-detector presets offered by plugins (the client shows one button each).
* `calib.source`: where each value comes from: `config`, `file` (metadata of the data file), `session` (set by a client
  with `calib`) or `null` (unknown; for `centre`: the middle of the detector).
* `calib.rotation_deg`, `calib.flip`: from detector to scan axes (below, "Centre of mass"); `null` = unknown.
* `scan_from`: for a stack of frames, what its scan shape was taken from (`option`, `header NAME`, `file name`,
  `assumed square`); `null` when the file has scan axes.
* `preview`: the data can answer `virtual` requests with `preview` (sparse and mapped data; not chunked HDF5).
* Session layers (virtual images and CoM maps kept by any client) are appended to `layers` with group `"virtual"`.

## Overlay primitives

Every primitive is a JSON object with `kind`, detector coordinates, `group` (string), `style` and optionally
`key` (int or string). Plugins never name colours; the client maps `style` to its theme:

| style | meaning | current colour |
|---|---|---|
| `fg` | neutral foreground | white |
| `primary` | main result (e.g. a used fit) | green |
| `secondary` | second series (e.g. displacement) | orange |
| `muted` | inactive / unused / background | grey |
| `accent` | model / prediction | yellow |
| `warn` | problem | red |

| kind | fields | drawn as |
|---|---|---|
| `circle` | `cy, cx, r, dash` (bool, default false) | circle of radius `r` px |
| `marker` | `cy, cx, shape`: `"plus"`, `"cross"` (×) or `"dot"` | fixed screen size (≈5 CSS px) |
| `vector` | `cy, cx, dy, dx` | arrow from `(cy, cx)` to `(cy + s·dy, cx + s·dx)`; `s` = the client's vector scale (default 10, 0 hides vectors) |
| `label` | `cy, cx, text` | text whose baseline-left corner is at `(cy, cx)` |

**Keys.** A primitive and a table row with the same `key` belong together: hovering either highlights both
(highlighted primitives are drawn in white at double line width). Hovering the DP within `r + 3` px of a keyed
circle, or within 6 CSS px of a keyed marker, hovers that key (the nearest one wins).

## Info tables

A *result* is `{"prims": [prim, ...], "tables": [table, ...]}`. Two table kinds:

```json
{"kind": "kv", "title": "strain at pixel", "note": null,
 "rows": [{"label": "εxx", "value": 0.42, "sigma": 0.05, "unit": "%", "digits": 2, "signed": true, "warn": false}]}

{"kind": "table", "title": "spots", "key_label": "spot", "note": null,
 "columns": [{"name": "#", "unit": "", "digits": 0}, {"name": "|g|", "unit": "k", "digits": 1}],
 "rows": [{"key": 0, "cells": [0, 112.4], "style": null, "warn": [6]}]}
```

* `value` / cells are numbers, strings or `null` (shown as "—" in kv rows, empty in tables). `null` replaces
  NaN / inf everywhere: JSON has no NaN.
* `sigma` (optional, kv only) is printed as `± sigma` in the same unit and digits.
* `digits`: decimals for numbers (columns with unit `"k"` choose their own when converted to mrad / 1/nm).
  `signed`: print a leading `+` for positive values.
* `warn`: kv row flag / list of column indices of table cells to highlight (e.g. residual > 2 px).
* `style` on a table row: `null` or `"muted"` (e.g. a spot not used in the strain fit).
* `note`: an optional one-line message under the title (e.g. "no fit here (vacuum / too few spots)").
* `key_label`: what a key is called in the DP hover readout ("spot 3").

## WebSocket `/api/v1/datasets/{id}/ws`

Every server message is a binary frame: `u32 LE header length | JSON header | spaces to a multiple of 4 | payload`.
The server offers permessage-deflate (RFC 7692, level 1); browsers negotiate it themselves, and it shrinks
DP frames to roughly a third (measured on sparse 512×512 data) for 1–10 ms of server time per frame.
Client messages are JSON text frames.

| direction | op | content |
|---|---|---|
| client → | `hello` | `{"op": "hello", "protocol": 1, "accept": ["u2"]}`; optional, but a client that sends it learns about a mismatch early. `accept` (optional) lists the DP value types the client decodes besides `f4` |
| ← server | `hello` | `{"op": "hello", "protocol": 1, "version": "0.6.0", "accept": ["u2"], "calib": {...}}` (the accepted types it may send; the calibration as in the dataset meta, which a client may have changed since); on a protocol mismatch the server sends `error` instead and closes with code 4001 |
| client → | `dp` | `{"op": "dp", "rid", "y0", "y1", "x0", "x1", "poses": null \| [k, ...], "inpaint": bool, "reduce"?, "mask"?}` (grid rectangle, end-exclusive; clipped to the grid). `"reduce": "max"`: per pixel the largest value of any single frame, raw, instead of the sum. `"mask"`: only the positions whose bit is set: base64 of one bit per position of the rectangle, row by row, the first in the highest bit (`numpy.packbits`); the rectangle must then lie inside the grid |
| ← server | `dp` | header `{"op": "dp", "rid", "y0", "y1", "x0", "x1", "n", "total", "max", "ms", "enc", "nnz"?, "dtype", "result"}`; payload `enc = "sparse"`: `nnz` u32 flat indices then `nnz` values; `"dense"`: `sy*sx` values. Values are `dtype` `"f4"` (float32) or, for a client that accepted it, `"u2"` (uint16): only when every value is a whole number in 0–65535 (DPs without inpainting), so decoding is exact either way. A missing `dtype` means `f4` |
| client → | `virtual` | `{"op": "virtual", "rid", "det": {...}}` or `"dets": [{...}, ...]` (1–8 detectors, one image each) or `"com": {...}` (below), `"inpaint": bool`, `"preview"?`, `"keep"?`. A new request cancels the running one. `"keep": false`: no session layer is made of the images (default: one each) |
| ← server | `virtual` | progress frames `{"op": "virtual", "rid", "k": K, "done", "total", "final": false, "shape": [ny, nx], "ranges": [[lo, hi], ...], "names": [...], "display": [{"cmap", "symmetric", "unit", "range"}, ...]}` + `K*ny*nx` f32 (rows below `done` are not computed yet); one final frame with `"final": true`, `"layers": [id, ...]` (not with `keep: false`), `"seconds"` and the finished images |
| ← server | `virtual` (preview) | the only answer to a request with `"preview": true`: `"preview": true, "final": true, "step": s, "names"` and, per image, only every s-th row and column: `ceil(ny/s) * ceil(nx/s)` f32 (`shape` is still the grid). For `com` with sums that are in memory already the preview is complete (`s` = 1). `s` adapts so that a preview takes about 50 ms. The values are exact, but the image is coarse: it is never cached, kept or listed. Send one at a time, the next when the answer is there |
| client → | `keep` | `{"op": "keep", "rid", "image": rid}`: make session layers of the finished images of the `virtual` request `image`. Only the last request can be kept, until the next `virtual` request of any kind; otherwise the answer is an `error` |
| ← server | `kept` | `{"op": "kept", "rid", "layers": [id, ...], "names": [...], "display": [...]}` |
| client → | `drop` | `{"op": "drop", "rid", "layer": id}`: remove a session layer; answered by `{"op": "dropped", "rid", "layer"}` |
| client → | `calib` | `{"op": "calib", "rid", "set": {...}}`: change calibration values (keys of the config's `[calib]`, `centre` as `[cy, cx]`; `null` = unknown again) for all clients until the server stops. Configs are not written |
| ← server | `calib` | `{"op": "calib", "rid", "calib": {...}}`: the calibration as in the dataset meta (or an `error`). Sent to every connection of the dataset, to the others with `rid` null |
| client → | `cancel` | `{"op": "cancel"}` cancels the running virtual image |
| ← server | `error` | `{"op": "error", "rid", "message"}` (`rid` null if the request could not be parsed) |

`result` in a `dp` reply: for a single grid pixel the merged `point()` results of all plugins, for a larger
rectangle the merged `region()` results; `null` when no plugin has anything to say (for a rectangle the client
then shows "ROI: values per pixel only"), and with a `mask`.

Detectors (`det`): `{"kind": "ring", "cy"?, "cx"?, "r0"?, "r1", "a0"?, "a1"?}` (from angle `a0` to `a1` in degrees from x
towards y; default the whole circle), `{"kind": "disk", "cy"?, "cx"?, "r1"}` (centre
defaults to `calib.centre`, `r0` to 0), `{"kind": "rect", "y0", "y1", "x0", "x1"}`, `{"kind": "spots",
"points": [[y, x], ...], "r"}`; all in detector px. `{"kind": "combine", "parts": [{"det": {...}, "weight": 1}, ...]}` is the
weighted sum of up to 16 of them (weight 1 by default, −1 subtracts); not as the region of a CoM map.

### Centre of mass

`"com": {"maps": [...], "region": det | null, "pose": 0, "rotation_deg": null, "flip": null, "descan": true, "highpass": 0}`
in a `virtual` request asks for maps made from the centre of mass (CoM) of every pattern. All fields are optional.

| `maps` | image | unit |
|---|---|---|
| `x`, `y` | shift of the CoM | mrad, or px without `k_per_px` |
| `magnitude`, `direction` | its length and angle (from x towards y; NaN where it is below the noise; `range` = [−180, 180]) | as `x`; ° |
| `icom` | the potential whose gradient is closest to the shifts, mean 0 | rad (the phase of a thin specimen) with `inv_nm_per_px` and a scan step in a known unit, else a product of units |
| `dcom` | divergence of the shifts | per scan step |

* `region`: the pixels used, any detector but `combine`; `null` = a disk of 1.3 × the radius of the bright-field disk (`X-Fit`), or
  the whole detector when there is none. Single hot and dead pixels of the mean pattern are left out. A frame with less than
  1 % of the usual intensity there counts as empty: NaN in every map.
* `pose`: poses have their own centre and drift, so one is used, never their sum.
* Shifts are measured from `calib.centre`. `descan`: a plane fitted to x and y (offset and movement of the beam over the
  scan) is subtracted; `icom` always does this.
* Scan axes = R(`rotation_deg`) · F · detector axes: F negates y if `flip`, R turns from x towards y. `null` = the
  calibration's value, and if that is unknown, detector axes. `"auto"`: the values of `fit`, for the given `flip` if there is one; an `error` if there is no fit.
* `highpass`: `icom` only, the period in scan px that is damped to a half (longer ones more); 0 = off.

The header of every frame then has `"com"`: `{"maps", "region": name, "pose", "rotation_deg", "flip", "descan", "highpass",
"bad": {"hot", "dead"}, "fit"}`. `fit` is the rotation that leaves the least curl: `{"ok": true, "rotation_deg", "flip",
"quality", "candidates"}` (`flip: null`: both fit equally well, `rotation_deg` is then the one for `calib.flip`; `rotation_deg` + 180 is always as good) or `{"ok": false,
"reason", "candidates"}`; `null` in coarse previews. The server keeps the sums of the last regions: another map or
parameter of the same region does not read the data again.

## Plugins (server side)

A plugin turns results of an external analysis into layers, overlay primitives and info tables. Plugins are
found through the `stemview.plugins` entry-point group; the entry point names a class (see
`stemview.plugins.base`):

```python
class MyPlugin(PluginBase):
    type = "my_plugin"
    class Options(PluginOptions):        # pydantic; Ref / PathStr fields resolve relative to the TOML file
        result: PathStr
    def __init__(self, options: Options, ctx: PluginContext): ...
    def layers(self) -> dict[str, Layer]: ...                 # real-space maps, layer id -> Layer
    def overlay_groups(self) -> list[dict]: ...               # [{"id", "visible"}]
    def static_overlay(self) -> list[dict]: ...               # prims that do not depend on the position
    def point(self, gy, gx) -> dict | None: ...               # result at one grid pixel
    def region(self, gy0, gy1, gx0, gx1) -> dict | None: ...  # optional: result for a rectangle
    def detectors(self) -> list[dict]: ...                    # virtual-detector presets [{"name", "det"}]
```

A dataset config enables a plugin with a `[[plugin]]` table: `type` (entry-point name), optional `id`
(default: `type`; unique per dataset), and the plugin's options. Unknown types and invalid options are config
errors with the file and field path. Build primitives and tables with `stemview.overlay`.
