"""Datasets: a Stack of readers (poses) + detector Correction + Calibration + real-space layers.

A dataset is a *grid* of scan positions (gy, gx). Pose k sees grid position (gy, gx) at its scan position
(gy + y0 - dy_k, gx + x0 - dx_k), where (y0, x0) is the grid origin in pose-0 scan coordinates and (dy_k, dx_k) the
pose's scan shift; pose-k detector pixel p corresponds to frame-0 detector pixel p - off_k (DP-centre offset).
See core/stack.py. File formats live in readers/; analysis results (layers, overlays, info tables) come from
plugins/ (docs/protocol-v1.md).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
from collections import OrderedDict
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from pydantic import ValidationError

from .com import Com, com_weights
from .config import CalibCfg, ConfigError, DatasetConfig, as_config, format_errors, load_array
from .core import Calibration, Correction, Stack
from .core.cache import data_fingerprint
from .layers import Layer
from .overlay import kv, merge, result
from .overview import Overview, make_overview
from .plugins import PluginContext, plugin_class
from .protocol import jsonable
from .readers import open_reader
from .readers.raw_csr import RawCSRReader

__all__ = ["Dataset", "Layer", "open_csr"]
log = logging.getLogger("stemview")
CACHE_VERSION = 3                  # bump when a cached virtual image could differ (3: NaN under a weight of 0)


def open_csr(toml_path):
    """raw_csr descriptor -> (nav_shape, int64 row pointer with leading 0, indices memmap, values memmap)."""
    r = RawCSRReader(toml_path)
    return r.nav_shape, r.ptr, r.idx, r.val


class Dataset:
    def __init__(self, cfg: DatasetConfig | dict):
        """`cfg`: a validated DatasetConfig, or a v1 dict (relative paths: working directory)."""
        self.cfg = cfg = as_config(cfg)
        self.id, self.name = cfg.id, cfg.label
        where = cfg.where
        readers = []
        for k, loc in enumerate(cfg.source.poses):
            try:
                readers.append(open_reader(cfg.source.reader, loc, **cfg.source.options))
            except (OSError, ValueError, TypeError, KeyError, ImportError) as e:
                raise ConfigError(f"{where(f'source.poses[{k}]')}: {e}") from None
        sig = tuple(readers[0].sig_shape)
        self.correction = self._correction(cfg, sig)
        a = cfg.align
        try:
            self.stack = Stack(readers,
                               None if a.scan_shifts is None else load_array(a.scan_shifts, where("align.scan_shifts")),
                               None if a.dp_offsets is None else load_array(a.dp_offsets, where("align.dp_offsets")),
                               a.grid, self.correction)
        except ValueError as e:
            raise ConfigError(f"{where('align')}: {e}") from None
        c = cfg.calib
        centre = ((sig[0] - 1) / 2, (sig[1] - 1) / 2) if c.centre is None else \
            np.asarray(load_array(c.centre, where("calib.centre")), float).ravel()
        if len(centre) != 2:
            raise ConfigError(f"{where('calib.centre')}: expected (cy, cx), got {len(centre)} values")
        self.given_centre = None if c.centre is None else tuple(centre)     # calibrate() may move calib.centre
        self.calib, self.calib_source = self._calibration(c, tuple(centre), getattr(readers[0], "metadata", {}))
        self.pacbed = self._pacbed(cfg)                                 # inpainted, frame-0 PACBED (or None)
        self.plugins: list = self._plugins(cfg)                         # Plugin instances, config order
        self._plugin_errors: set = set()                                # (plugin id, method) already logged
        self.layers: dict[str, Layer] = {}
        owner = {}                                                      # layer id -> "plugin[0] (id)" / "layer[1]"
        for i, p in enumerate(self.plugins):
            for lid, layer in p.layers().items():
                who = f"plugin[{i}] ({cfg.plugin[i].id})"
                self._claim(owner, lid, who, f"{cfg.origin}: {who}")
                self.layers[lid] = layer
        for i, lc in enumerate(cfg.layer):
            self._claim(owner, lc.id, f"layer[{i}]", where(f"layer[{i}].id"))
            arr = load_array(lc.array, where(f"layer[{i}].array"))
            if arr.ndim != 2:
                raise ConfigError(f"{where(f'layer[{i}].array')}: a layer must be 2D, got shape {arr.shape}")
            if arr.shape != self.shape:
                log.warning("%s: shape %s, the grid is %s", where(f"layer[{i}].array"), arr.shape, self.shape)
            self.layers[lc.id] = Layer(lc.name, lc.group, (lambda a=arr: a), lc.cmap, lc.symmetric, lc.unit)
        self._overview, self._overview_lock = None, threading.Lock()
        self._com: OrderedDict = OrderedDict()                          # (region, pose, inpaint) -> Com, the last few
        self.fingerprint = data_fingerprint(cfg.source.reader, cfg.source.poses, cfg.source.options, readers)

    @staticmethod
    def _calibration(c, centre, metadata) -> tuple[Calibration, dict]:
        """The config's calibration; what it leaves out comes from the data file. Second value: where each part is
        from ("config", "file" or None = unknown)."""
        v = {k: getattr(c, k) for k in ("k_per_px", "k_unit", "ht_kv", "scan_step", "scan_unit", "rotation_deg", "flip")}
        file = metadata.get("calib") or {}
        src = {k: None if getattr(c, k) is None else "config" for k in ("centre", "rotation_deg", "flip")}
        for key, unit in (("k_per_px", "k_unit"), ("ht_kv", None), ("scan_step", "scan_unit")):
            src[key] = "config" if key in c.model_fields_set else "file" if key in file else None
            if src[key] == "file":
                v[key] = file[key]
                if unit:
                    v[unit] = file[unit]
        return Calibration(centre, **v), src

    def calibrate(self, **values) -> None:
        """Changes calibration values (keys of [calib]) for as long as this object lives; None = unknown again. Plugins
        keep the calibration they were loaded with."""
        c = values.get("centre")
        if c is not None and not (isinstance(c, (list, tuple)) and len(c) == 2):
            raise ConfigError(f"calib.centre: expected [cy, cx], got {c!r}")           # no array references here
        try:
            new = CalibCfg.model_validate({k: v for k, v in values.items() if v is not None})
        except ValidationError as e:
            raise ConfigError(format_errors(e, "calib")) from None
        if unknown := values.keys() - CalibCfg.model_fields.keys():
            raise ConfigError(f"calib: unknown key {', '.join(sorted(unknown))}")
        v = {k: getattr(new, k) for k in values}
        if not all(math.isfinite(x) for a in v.values() for x in (a if isinstance(a, tuple) else (a,))
                   if isinstance(x, float)):
            raise ConfigError("calib: values must be finite")
        if "centre" in v and v["centre"] is None:
            v["centre"] = ((self.sig_shape[0] - 1) / 2, (self.sig_shape[1] - 1) / 2)
        calib = replace(self.calib, **v)
        try:
            fine = math.isfinite(calib.mrad_per_px) and math.isfinite(calib.inv_nm_per_px)
        except ArithmeticError:
            fine = False
        if not fine:
            raise ConfigError(f"calib: k_per_px {calib.k_per_px} {calib.k_unit} at {calib.ht_kv} kV is out of range")
        self.calib = calib
        self.calib_source = self.calib_source | {k: None if values[k] is None else "session" for k in values
                                                 if k in self.calib_source}

    def _plugins(self, cfg) -> list:
        out = []
        for i, pc in enumerate(cfg.plugin):
            loc = cfg.where(f"plugin[{i}]")
            ctx = PluginContext(pc.id, self.shape, self.sig_shape, self.calib,
                                lambda f, i=i: cfg.where(f"plugin[{i}].{f}"))
            try:
                out.append(plugin_class(pc.type)(pc.options, ctx))
            except ConfigError:
                raise
            except KeyError as e:
                raise ConfigError(f"{loc}: KeyError: {e}") from None
            except (OSError, ValueError) as e:
                raise ConfigError(f"{loc}: {e}") from None
        return out

    @staticmethod
    def _claim(owner: dict, lid: str, who: str, loc: str):
        """Register layer id `lid` for `who`; a second owner is a config error naming both."""
        if lid in owner:
            raise ConfigError(f"{loc}: layer id {lid!r} is already used by {owner[lid]}")
        owner[lid] = who

    @staticmethod
    def _correction(cfg, sig):
        cc, where = cfg.correction, cfg.where

        def arr(key):
            return None if getattr(cc, key) is None else load_array(getattr(cc, key), where(f"correction.{key}"))
        W = None
        if cc.inpaint is not None:
            try:
                W = sp.load_npz(cc.inpaint)
            except (OSError, ValueError) as e:
                raise ConfigError(f"{where('correction.inpaint')}: cannot read {cc.inpaint}: {e}") from None
        try:
            return Correction(sig, arr("mask"), arr("beam_stop"), arr("mask_idx"), W)
        except ValueError as e:
            raise ConfigError(f"{where('correction')}: {e}") from None

    def _pacbed(self, cfg):
        p, where = cfg.correction.pacbed, cfg.where
        if p is None:
            return None
        refs = p if isinstance(p, list) else [p]
        imgs = []
        for k, r in enumerate(refs):
            field = f"correction.pacbed[{k}]" if isinstance(p, list) else "correction.pacbed"
            im = load_array(r, where(field))
            if im.shape != self.sig_shape:                  # exact: a transposed array must not slip through
                raise ConfigError(f"{where(field)}: shape {im.shape}, the detector is {self.sig_shape}")
            imgs.append(im)
        if isinstance(p, list):                         # one per pose, own frame: inpaint each, then align and sum
            return self.stack.aligned_sum(imgs).astype(np.float32)
        return self.correction.inpaint(np.array(imgs[0], np.float64).ravel()).reshape(self.sig_shape) \
            .astype(np.float32)

    def overview(self) -> Overview:
        """Mean pattern, bright-field disk and detector presets (overview.py). Reads data the first time, so it is
        neither part of the constructor nor of meta(); concurrent callers wait for the same result."""
        with self._overview_lock:
            if self._overview is None:
                self._overview = make_overview(self)
            return self._overview

    # ------------------------------------------------------------------ shapes, calibration, correction
    shape = property(lambda self: self.stack.shape)          # grid (ny, nx)
    grid = property(lambda self: self.stack.grid)            # (y0, y1, x0, x1) in pose-0 scan coordinates
    sig_shape = property(lambda self: self.stack.sig_shape)
    n_sig = property(lambda self: self.stack.n_sig)
    n_poses = property(lambda self: self.stack.n_poses)
    poses = property(lambda self: self.stack.readers)
    centre = property(lambda self: np.array(self.calib.centre, np.float64))
    mrad_per_px = property(lambda self: self.calib.mrad_per_px)
    mask = property(lambda self: self.correction.mask)
    stop = property(lambda self: self.correction.stop)
    mask_idx = property(lambda self: self.correction.mask_idx)
    W = property(lambda self: self.correction.W)

    def add_layer(self, key, layer):
        self.layers[key] = layer

    def meta(self):
        """Dataset metadata, protocol v1 (docs/protocol-v1.md)."""
        c = self.calib
        return dict(id=self.id, name=self.name, shape=list(self.shape), grid=list(self.grid),
                    sig=list(self.sig_shape), n_poses=self.n_poses, inpaint=self.correction.has_inpaint,
                    calib=dict(centre=list(c.centre), k_per_px=c.k_per_px, k_unit=c.k_unit, ht_kv=c.ht_kv,
                               mrad_per_px=c.mrad_per_px, inv_nm_per_px=c.inv_nm_per_px, scan_step=c.scan_step,
                               scan_unit=c.scan_unit, rotation_deg=c.rotation_deg, flip=c.flip,
                               source=self.calib_source),
                    layers=[layer.info(k) for k, layer in self.layers.items()],
                    overlay_groups=self.overlay_groups(),
                    detectors=[d for p in self.plugins for d in self._call(p, "detectors", p.detectors, lambda e: [])],
                    plugins=[dict(id=p.ctx.id, type=p.type) for p in self.plugins], preview=self.stack.can_step,
                    scan_from=(getattr(self.poses[0], "metadata", None) or {}).get("scan_from"))

    def _call(self, p, what, fn, fallback, *args):
        """fn(*args) of plugin p; on an exception log it (with traceback the first time per plugin and method)
        and return fallback(exception): one broken plugin must not hide the others or the dataset list."""
        try:
            return fn(*args)
        except Exception as e:                                          # noqa: BLE001
            key = (p.ctx.id, what)
            if key not in self._plugin_errors:
                self._plugin_errors.add(key)
                log.exception("%s: plugin %s: %s failed (repeats are logged at debug level)", self.id, p.ctx.id,
                              what)
            else:
                log.debug("%s: plugin %s: %s failed: %s: %s", self.id, p.ctx.id, what, type(e).__name__, e)
            return fallback(e)

    def _error_result(self, p):
        return lambda e: result(tables=[kv(f"{p.ctx.id}: error", [], note=f"{type(e).__name__}: {e}")])

    def overlay_groups(self) -> list[dict]:
        """Union of the plugins' overlay groups, first declaration wins."""
        seen, out = set(), []
        for p in self.plugins:
            for g in self._call(p, "overlay_groups", p.overlay_groups, lambda e: []):
                if g["id"] not in seen:
                    seen.add(g["id"]); out.append(dict(id=g["id"], visible=bool(g.get("visible", True))))
        return out

    def static_overlay(self) -> list[dict]:
        return [prim for p in self.plugins for prim in self._call(p, "static_overlay", p.static_overlay, lambda e: [])]

    def point(self, gy, gx) -> dict | None:
        """Merged plugin results at one grid pixel, None if no plugin has one. A failing plugin contributes an
        error table instead of its result."""
        return merge(self._call(p, "point", p.point, self._error_result(p), gy, gx) for p in self.plugins)

    def region(self, gy0, gy1, gx0, gx1) -> dict | None:
        """Merged plugin results for a grid rectangle, None if no plugin has one (failures as in point())."""
        return merge(self._call(p, "region", p.region, self._error_result(p), gy0, gy1, gx0, gx1)
                     for p in self.plugins)

    def result(self, gy0, gy1, gx0, gx1) -> dict | None:
        """The plugins' result for a grid rectangle (point() for one pixel, region() for more), JSON-ready. A failure
        does not cost the user the DP: it is shown as a note in the info panel."""
        try:
            return jsonable(self.point(gy0, gx0) if (gy1 - gy0) * (gx1 - gx0) == 1 else
                            self.region(gy0, gy1, gx0, gx1))
        except Exception as e:                                          # noqa: BLE001
            log.exception("%s: plugin result for y %d:%d, x %d:%d failed", self.id, gy0, gy1, gx0, gx1)
            return result(tables=[kv("plugin error", [], note=f"{type(e).__name__}: {e}")])

    # ------------------------------------------------------------------ data access
    def dp(self, gy0, gy1, gx0, gx1, poses=None, inpaint=True):
        """Sum over the grid rectangle and the poses of inpainted, frame-0 aligned frames: (float32 (sy, sx), n)."""
        return self.stack.dp(gy0, gy1, gx0, gx1, poses, inpaint)

    def dp_where(self, pick, gy0=0, gx0=0, poses=None, inpaint=True, op="sum"):
        """dp() over the grid positions marked in the bool array `pick` (its corner at (gy0, gx0)); op="max": the largest
        value of any single frame per pixel, raw: weak spots of a few grains stand out."""
        return self.stack.dp_where(pick, gy0, gx0, poses, inpaint, op)

    def effective_weight(self, weight, inpaint=True):
        """Frame-0 detector weight -> effective weight (n_sig,) float64 on the raw data of a pose without DP
        offset (poses with an offset use the weight moved into their frame, see Stack.pose_weights)."""
        return self.correction.effective_weights(weight, inpaint)[0]

    def virtual(self, weight, inpaint=True, block=16, cancel=None, progress=None, poses=None, drop=None):
        """Virtual image of frame-0 detector weights: (sy, sx) or (n_sig,) -> (ny, nx) float32; (K, sy, sx) or
        (K, n_sig) -> (K, ny, nx). Calls progress(img, done_rows) per block; cancel() -> True returns None."""
        w = np.asarray(weight)
        single = w.ndim == 1 or w.shape == self.sig_shape
        prog = progress if progress is None or not single else (lambda img, done: progress(img[0], done))
        img = self.stack.virtual(w.reshape(-1, self.n_sig), inpaint, block, cancel, prog, poses, drop)
        return img[0] if img is not None and single else img

    def virtual_cached(self, weights, inpaint=True, cache=None, cancel=None, progress=None, poses=None, drop=None):
        """virtual() of (K, sy, sx) weights through a VirtualCache (None: no cache): ((K, ny, nx) float32 or None if
        cancelled, True if it came from the cache). A cache problem is logged and never fails the request."""
        K, key = len(weights), None
        if cache is not None:
            try:
                key = self.virtual_key(weights, inpaint, poses, drop)
                img = cache.get(key)
                if img is not None and K == 1 and img.shape == self.shape:
                    img = img[None]                                     # single images are stored (ny, nx)
                if img is not None and img.shape == (K, *self.shape) and img.dtype == np.float32:
                    return img, True
                if img is not None:
                    log.warning("%s: ignoring a cached image of shape %s", self.id, img.shape)
            except Exception:                                           # noqa: BLE001
                log.warning("%s: virtual cache lookup failed", self.id, exc_info=True)
        img = self.virtual(weights, inpaint, cancel=cancel, progress=progress, poses=poses, drop=drop)
        if img is not None and key is not None:
            try:
                cache.put(key, img[0] if K == 1 else img)
            except Exception:                                           # noqa: BLE001
                log.warning("%s: virtual cache store failed", self.id, exc_info=True)
        return img, False

    def com(self, request, inpaint=True, cache=None, cancel=None, progress=None, step=None) -> tuple[Com | None, bool]:
        """The centre-of-mass sums of a ComRequest's region and pose, and whether they were known already (memory, disk
        cache); (None, False) if cancelled. Calls progress(Com of the rows done so far, done_rows). `step`: if the sums
        are not in memory, only every step-th row and column (a preview)."""
        key = (json.dumps(request.region, sort_keys=True), request.pose, bool(inpaint))
        if key in self._com:
            self._com.move_to_end(key)
            return self._com[key], True
        w, drop, bad = com_weights(self, request)
        poses = [request.pose]
        if step is not None:
            return Com(self, self.stack.preview(w.reshape(3, -1), inpaint, step, poses, drop), bad, step), False
        prog = None if progress is None else (lambda s, done: progress(Com(self, s, bad), done))
        sums, cached = self.virtual_cached(w, inpaint, cache, cancel, prog, poses, drop)
        if sums is None:
            return None, False
        self._com[key] = out = Com(self, sums, bad)
        while len(self._com) > 3:
            self._com.popitem(last=False)
        return out, cached

    def virtual_key(self, weight, inpaint=True, poses=None, drop=None) -> str:
        """Disk-cache key of a virtual image: data fingerprint, alignment and the exact per-pose kernel weights
        (which include mask, inpainting operator and the inpaint flag)."""
        st = self.stack
        some = {} if poses is None else dict(poses=list(poses))
        h = hashlib.sha256(json.dumps(dict(some, v=CACHE_VERSION, id=self.id, data=self.fingerprint, grid=st.grid,
                                           nav=[list(r.nav_shape) for r in st.readers],
                                           shifts=st.scan_shifts.tolist(), offsets=st.dp_offsets.tolist(),
                                           inpaint=bool(inpaint)), sort_keys=True, default=str).encode())
        for w in st.pose_weights(np.asarray(weight).reshape(-1, self.n_sig), inpaint, drop):
            h.update(w.tobytes())
        return h.hexdigest()

