"""Headless access for scripts and AI agents: what the browser client shows, without a server or a browser.

    from stemview.headless import open_dataset, dp, layer, virtual, calibrate, save
    ds = open_dataset("configs/scan1.toml")
    img, info = dp(ds, y=50, x=500)                         # (sy, sx) float32 + JSON-ready description
    vimg, info = virtual(ds, [{"kind": "ring", "r0": 40, "r1": 90}])
    save("adf.png", vimg[0])                                # or .npy for the values

Every `info` is plain JSON (no NaN, no numpy types). The command line (`stemview info | schema | dp | layer |
virtual | com | calibrate`, see cli.py) prints it. Problems raise ConfigError with a one-line message.
"""
from __future__ import annotations

import logging
import time
import tomllib
from pathlib import Path

import numpy as np

from . import __version__
from .com import com_request
from .config import DatasetConfig, data_config, dump_toml, parse_v1, portable, read_config, toml_kind, url_id, with_calib
from .core.cache import file_part
from .data import Dataset
from .detectors import KINDS, MAX_DETECTORS, describe, detector_weight, normalize_detector
from .errors import ConfigError
from .plugins import available_plugins, plugin_class
from .protocol import PROTOCOL, jsonable
from .readers import available_readers
from .render import CMAPS, SCALES, spectrum, to_rgb, write_png

log = logging.getLogger("stemview")


# --------------------------------------------------------------------------- what is installed, what a config says
def environment() -> dict:
    return dict(name="stemview", version=__version__, protocol=PROTOCOL, readers=available_readers(),
                plugins=available_plugins())


def schema() -> dict:
    """JSON Schema of a dataset config (format v1), of every installed plugin's options and the detector kinds.
    Array references ("file.npz:key", inline lists) and paths have no type in the schema: see README.md."""
    plugins = {}
    for name in available_plugins():
        try:
            plugins[name] = plugin_class(name).Options.model_json_schema()
        except Exception as e:                                     # noqa: BLE001  a broken third-party plugin
            plugins[name] = {"error": f"{type(e).__name__}: {e}"}
    return dict(config=DatasetConfig.model_json_schema(), plugins=plugins, readers=available_readers(),
                detectors=KINDS, cmaps=list(CMAPS), scales=list(SCALES))


def load(files, only=None, source=None) -> tuple[dict[str, Dataset], list[str]]:
    """Datasets of the config / data files (id -> Dataset) and the problems of those that did not load, one line each.
    `source`: reader options for data files."""
    datasets, errors = {}, []
    for f in files:
        for c in read_config(f, source):
            if isinstance(c, ConfigError):
                errors.append(str(c))
            elif only and c.id not in only:
                continue
            elif c.id in datasets:
                errors.append(f"{c.origin}: duplicate dataset id {c.id!r}")
            else:
                try:
                    datasets[c.id] = Dataset(c)
                except ConfigError as e:
                    errors.append(str(e))
                except Exception as e:                             # noqa: BLE001  report, do not stop the others
                    log.debug("loading %s failed", c.origin, exc_info=True)
                    errors.append(f"{c.origin}: {type(e).__name__}: {e}")
    return datasets, errors


def describe_dataset(ds: Dataset) -> dict:
    """Dataset meta (protocol v1), the config it came from and what the readers found in the data files."""
    return jsonable(dict(ds.meta(), config=ds.cfg.origin, pacbed=ds.pacbed is not None,
                         source=dict(reader=ds.cfg.source.reader, poses=ds.cfg.source.poses,
                                     metadata=[getattr(r, "metadata", None) for r in ds.poses])))


def open_dataset(config, dataset: str | None = None, source: dict | None = None) -> Dataset:
    """The dataset of a config or data file (`dataset`: its id, needed only when a config holds several; `source`:
    reader options for a data file, e.g. {"scan": [256, 256]})."""
    from .cli import config_files

    datasets, errors = load(config_files([config] if isinstance(config, (str, Path)) else config),
                            [dataset] if dataset else None, source)
    if dataset is None and len(datasets) > 1:
        raise ConfigError(f"several datasets ({', '.join(datasets)}): pick one with --dataset ID")
    if datasets:                                   # the one asked for (`only`), or the only one
        for e in errors:
            log.warning("skipped: %s", e)
        return next(iter(datasets.values()))
    what = f"no dataset {dataset!r} loaded" if dataset else "no dataset loaded"
    raise ConfigError("\n".join([what, *errors]) if errors else what)


def init(file, output=None, source=None, force=False) -> dict:
    """The config of a data file, checked by opening it: {"toml", "file" (written, or null), "dataset"}. The scan shape
    and the calibration the file holds are written out, so the config keeps its meaning if the file is renamed."""
    data, out = Path(file_part(str(file))), None if output is None else Path(output).expanduser()
    if data.is_dir():
        raise ConfigError(f"{file} is a directory: name one data file")
    if data.suffix.lower() == ".toml" and data.is_file() and toml_kind(data) == "config":
        raise ConfigError(f"{file} is a config already")
    if out is not None and out.suffix != ".toml":
        raise ConfigError(f"{out}: the name of a config must end in .toml")
    if out is not None and out.exists() and data.exists() and out.samefile(data):
        raise ConfigError(f"{out} is the data file itself: choose another name")
    ds = open_dataset(file, source=source)
    reader = ds.poses[0]
    cfg = data_config(file, source)
    if (getattr(reader, "metadata", None) or {}).get("scan_from"):
        cfg["source"]["scan"] = list(ds.shape)
    pose = cfg["source"]["poses"][0]
    cfg["source"]["poses"] = [pose if out is None else portable(pose, out.parent.resolve())]
    if out is not None:
        cfg["id"] = url_id(out.stem)
    calib = {k: getattr(ds.calib, k) for part, unit in (("k_per_px", "k_unit"), ("ht_kv", None), ("scan_step", "scan_unit"))
             if ds.calib_source[part] == "file" for k in (part, unit) if k}
    text = dump_toml(cfg | ({"calib": calib} if calib else {}))
    if out is not None:
        parse_v1(tomllib.loads(text), str(out), out.parent)                      # what is written can be read
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w" if force else "x") as f:
                f.write(text)
        except FileExistsError:
            raise ConfigError(f"{out} exists (use --force to overwrite it)") from None
        except OSError as e:
            raise ConfigError(f"{out}: {e}") from None
    return dict(toml=text, file=None if out is None else str(out), dataset=describe_dataset(ds))


# --------------------------------------------------------------------------- data
def stats(a) -> dict:
    a = np.asarray(a)
    v = a[np.isfinite(a)]
    out = dict(shape=list(a.shape), finite=int(v.size), nan=int(a.size - v.size))
    if v.size:
        out.update(min=float(v.min()), max=float(v.max()), mean=float(v.mean()), sum=float(v.sum(dtype=np.float64)))
    return out


def dp(ds: Dataset, y: int | None = None, x: int | None = None, h: int | None = None, w: int | None = None, poses=None,
       inpaint: bool = True, where=None, maximum: bool = False):
    """Diffraction pattern of grid pixel (y, x), or the sum over the h x w rectangle starting there (without y and x: the
    whole scan): ((sy, sx) float32, info). `info["result"]` holds the plugins' tables / primitives for that pixel or
    region.

    `where`: only the positions marked in a bool map, or (layer id, lo, hi): where lo <= layer <= hi. `maximum`: per
    pixel the largest value of any single raw frame instead of the sum."""
    ny, nx = ds.shape
    if (y is None) != (x is None):
        raise ConfigError("give both y and x, or none of them for the whole scan")
    if y is None:
        y, x, h, w = 0, 0, ny if h is None else h, nx if w is None else w
    h, w = 1 if h is None else h, 1 if w is None else w
    if h < 1 or w < 1 or not (0 <= y and y + h <= ny and 0 <= x and x + w <= nx):
        raise ConfigError(f"{ds.id}: y {y}:{y + h}, x {x}:{x + w} is outside the grid (ny, nx) = ({ny}, {nx})")
    if poses is not None:
        bad = [k for k in poses if not 0 <= k < ds.n_poses]
        if bad:
            raise ConfigError(f"{ds.id}: no pose {bad[0]} (the dataset has {ds.n_poses}: 0..{ds.n_poses - 1})")
    said, pick = {}, np.ones((h, w), bool)
    if where is not None:
        if isinstance(where, (tuple, list)):
            said = dict(zip(("layer", "lo", "hi"), where))
            a, _ = layer(ds, said["layer"])
            where = (a >= said["lo"]) & (a <= said["hi"])
        if np.shape(where) != ds.shape:
            raise ConfigError(f"{ds.id}: the map for `where` has shape {np.shape(where)}, the grid is {ds.shape}")
        pick = np.asarray(where, bool)[y:y + h, x:x + w]
        said["positions"] = int(pick.sum())
        if not said["positions"]:
            raise ConfigError(f"{ds.id}: no position " + (f"has {said['layer']} between {said['lo']:g} and {said['hi']:g} (its values: "
                              f"{np.nanmin(a):g} to {np.nanmax(a):g})" if "layer" in said and np.isfinite(a).any() else "is selected"))
    t0 = time.perf_counter()
    if where is None and not maximum:
        img, n = ds.dp(y, y + h, x, x + w, poses, inpaint)
    else:
        img, n = ds.dp_where(pick, y, x, poses, inpaint, "max" if maximum else "sum")
    iy, ix = np.unravel_index(int(np.argmax(np.where(np.isfinite(img), img, -np.inf))), img.shape)
    info = dict(dataset=ds.id, kind="dp", rect=dict(y0=y, y1=y + h, x0=x, x1=x + w), where=said or None,
                reduce="max" if maximum else "sum", frames=int(n), poses=list(poses) if poses is not None else None,
                inpaint=bool(inpaint and not maximum and ds.correction.has_inpaint), stats=stats(img),
                argmax=[int(iy), int(ix)], centre=list(ds.calib.centre), seconds=round(time.perf_counter() - t0, 3),
                result=None if where is not None else ds.result(y, y + h, x, x + w))
    return img, jsonable(info)


def fft(ds: Dataset, img) -> tuple[np.ndarray, dict]:
    """Spectra (render.spectrum) of one map or a stack of maps, and their axes: zero frequency at pixel `zero`, `per_px`
    in `unit`."""
    step, unit = (ds.calib.scan_step, ds.calib.scan_unit) if ds.calib.scan_step else (1, "px")
    out = np.stack([spectrum(a) for a in img]) if np.ndim(img) == 3 else spectrum(img)
    n = out.shape[-1]
    return out, dict(zero=[n // 2, n // 2], per_px=1 / (n * step), unit=f"1/{unit}")


def layer(ds: Dataset, lid: str):
    """A real-space layer: ((ny, nx) float32, info)."""
    if lid not in ds.layers:
        raise ConfigError(f"{ds.id}: no layer {lid!r} (available: {', '.join(ds.layers) or 'none'})")
    a = ds.layers[lid].array()
    return a, jsonable(dict(dataset=ds.id, kind="layer", layer=ds.layers[lid].info(lid), stats=stats(a)))


def config_path(ds: Dataset) -> Path:
    """The config file of a dataset; ConfigError if it was opened from a data file."""
    path = Path(ds.cfg.origin)
    if path.suffix.lower() != ".toml" or toml_kind(path) != "config":           # (never parse a data file as text)
        raise ConfigError(f"{ds.cfg.origin} is not a config: write one with `stemview init` first")
    return path


def write_calib(ds: Dataset, values: dict) -> str | None:
    """Puts calibration values into the [calib] table of the dataset's config; its path, None if there are none."""
    path = config_path(ds)
    if not values:
        return None
    try:
        path.write_bytes(with_calib(path.read_bytes().decode(), values).encode())       # line endings stay
    except OSError as e:
        raise ConfigError(f"{path}: {e}") from None
    return str(path)


def calibrate(ds: Dataset, semi_angle: float | None = None, cache=None, **values):
    """The mean pattern and what it says about the detector: ((sy, sx) float32, info). `info["fit"]` is the
    bright-field disk (centre, radius in px) or the reason why there is none, `info["detectors"]` the presets made
    from it, `info["frames"]` [used, in the scan] (null: the pattern comes from the config), `info["bad"]` the single
    hot and dead pixels ([y, x], at most 100 each).

    `info["set"]` are the calibration values that follow: the fitted centre if none is configured, k_per_px from the
    convergence `semi_angle` (mrad), and `values` (keys of [calib]; rotation_deg="auto": from the CoM). They hold for
    `ds`; write_calib() puts them into its config file."""
    t0 = time.perf_counter()
    ov, new = ds.overview(), {k: v for k, v in values.items() if v is not None}
    if ov.fit["ok"] and ds.calib_source["centre"] is None:
        new.setdefault("centre", ov.fit["centre"])
    if semi_angle is not None:
        if not ov.fit["ok"] or not semi_angle > 0:
            raise ConfigError(f"{ds.id}: semi-angle {semi_angle}: " + (
                "must be > 0" if ov.fit["ok"] else f"no bright-field disk to compare with: {ov.fit['reason']}"))
        new.update(k_per_px=float(f"{semi_angle / ov.fit['radius']:.5g}"), k_unit="mrad")
    fit = None
    if new.get("rotation_deg") == "auto":
        fit = ds.com(com_request({}, ds), cache=cache)[0].rotation(new.get("flip"))
        if not fit["ok"]:
            raise ConfigError(f"{ds.id}: rotation: {fit['reason']}")
        new.update({k: fit[k] for k in ("rotation_deg", "flip") if fit[k] is not None})
    ds.calibrate(**new)
    return ov.pattern, jsonable(dict(dataset=ds.id, kind="calibrate", frames=ov.frames, fit=ov.fit,
                                     detectors=ov.detectors, calib=ds.meta()["calib"],
                                     centre_configured=ds.cfg.calib.centre is not None,
                                     bad={k: np.argwhere(b)[:100] for k, b in zip(("hot", "dead"), ov.bad)},
                                     set=new, rotation_fit=fit, stats=stats(ov.pattern),
                                     seconds=round(time.perf_counter() - t0, 3)))


def _detectors(ds, dets) -> list[dict]:
    """Detector descriptions or names of presets -> normalized detectors."""
    presets = {d["name"]: d["det"] for d in ds.meta()["detectors"]}
    if any(isinstance(d, str) and d not in presets for d in dets):
        presets = {d["name"]: d["det"] for d in ds.overview().detectors} | presets
    try:
        return [normalize_detector(presets[d] if isinstance(d, str) and d in presets else d, ds) for d in dets]
    except (ValueError, KeyError, TypeError) as e:
        raise ConfigError(f"{ds.id}: detector: {e} (kinds: {', '.join(KINDS)}; presets: "
                          f"{', '.join(presets) or 'none'})") from None


def virtual(ds: Dataset, dets: list[dict], inpaint: bool = True, cache=None):
    """Virtual images of 1 to 8 detectors in one pass over the data: ((K, ny, nx) float32, info). Detectors as in
    the protocol ({"kind": "ring", "r0": 40, "r1": 90}, ...) or a preset's name: a plugin's (`info` lists them under
    "detectors" in the dataset meta) or one of `calibrate` (BF, ABF, ADF, HAADF, total). `cache`: a core.VirtualCache shared with `serve`, or None."""
    if not 1 <= len(dets) <= MAX_DETECTORS:
        raise ConfigError(f"give 1 to {MAX_DETECTORS} detectors, got {len(dets)}")
    dets = _detectors(ds, dets)
    w = np.stack([detector_weight(d, ds) for d in dets])
    t0 = time.perf_counter()
    img, cached = ds.virtual_cached(w, inpaint, cache)
    info = dict(dataset=ds.id, kind="virtual", detectors=dets, names=[describe(d, ds) for d in dets],
                pixels=[int(np.count_nonzero(m)) for m in w], inpaint=bool(inpaint and ds.correction.has_inpaint),
                cached=cached, seconds=round(time.perf_counter() - t0, 3), stats=[stats(a) for a in img])
    return img, jsonable(info)


def com(ds: Dataset, maps=("x", "y"), region=None, inpaint: bool = True, cache=None, **request):
    """Maps made from the centre of mass of the pattern: ((K, ny, nx) float32, info). `maps`: x, y, magnitude,
    direction, icom, dcom; `region`: a detector or preset name (default: 1.3 x the bright-field disk); the rest as in
    com.ComRequest (pose, rotation_deg, flip, descan, highpass). `info["com"]` says what was done, with the rotation
    that would make the field curl-free under "fit"; `info["display"]` has unit and colormap per map."""
    t0 = time.perf_counter()
    try:
        r = com_request(dict(request, maps=maps, region=None if region is None else _detectors(ds, [region])[0]), ds)
    except ValueError as e:
        raise ConfigError(f"{ds.id}: {e}") from None
    c, cached = ds.com(r, inpaint, cache)
    try:
        c.check(r)
    except ValueError as e:
        raise ConfigError(f"{ds.id}: {e}") from None
    img, info = c.maps(r)
    return img, jsonable(dict(info, dataset=ds.id, kind="com", inpaint=bool(inpaint and ds.correction.has_inpaint),
                              cached=cached, seconds=round(time.perf_counter() - t0, 3), stats=[stats(a) for a in img]))


# --------------------------------------------------------------------------- files
def save(path, a, meta: dict | None = None, each: list[dict] | None = None, **render) -> tuple[list[str], list | dict | None]:
    """Write a 2D image (or a (K, ny, nx) stack) to `path`: .npy = the float32 values (a stack stays one file),
    .png = a picture (render.to_rgb options, `each`: defaults per image; a stack of K > 1 becomes path_0.png, ...).
    Returns (files written, the rendering of the PNG, or of each if there are several, or None)."""
    path = Path(path).expanduser()
    a = np.asarray(a, np.float32)
    try:
        if path.suffix == ".npy":
            np.save(path, a[0] if a.ndim == 3 and len(a) == 1 else a)
            return [str(path)], None
        if path.suffix != ".png":
            raise ConfigError(f"output {path}: use .npy (values) or .png (picture)")
        imgs = a if a.ndim == 3 else a[None]
        files, done = [], []
        for i, im in enumerate(imgs):
            p = path if len(imgs) == 1 else path.with_name(f"{path.stem}_{i}.png")
            rgb, how = to_rgb(im, **dict(each[i] if each else {}, **render))
            write_png(p, rgb, None if meta is None else jsonable(dict(meta, render=how, index=i)))
            files.append(str(p)); done.append(how)
        return files, done if len(done) > 1 else done[0]
    except (OSError, ValueError) as e:
        raise ConfigError(f"output {path}: {e}") from None
