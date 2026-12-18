"""stemview web server: tornado REST + WebSocket, and the web client. Wire format: docs/protocol-v1.md.

  GET /                                      -> the web client (src/stemview/web/, built from frontend/)
  GET /assets/<file>                         -> its scripts, styles and workers (content-hashed names)
REST (a trailing slash is optional on every route)
  GET /api/v1/info                           -> {"name", "version", "protocol", "readers", "plugins"}
  GET /api/v1/datasets/                      -> [meta, ...]
  GET /api/v1/datasets/<id>/layers/<layer>   -> float32 image (headers X-Shape, X-Range)
  GET /api/v1/datasets/<id>/detector         -> float32 PACBED + uint8 mask (1 = inpainted, 2 = beam stop)
  GET /api/v1/datasets/<id>/overlay          -> [prim, ...] static overlay primitives of all plugins
WebSocket /api/v1/datasets/<id>/ws           (same-origin browsers, the Tauri shell, and clients without Origin)
  client -> {"op": "hello", "protocol", "accept": ["u2"]?}  -> hello (+ accepted DP dtypes), or error + close 4001
  client -> {"op": "dp", "rid", "y0", "y1", "x0", "x1", "poses": null|[k..], "inpaint": bool}
  client -> {"op": "virtual", "rid", "det": {...} | "dets": [{...}, ...], "inpaint": bool}   (latest request wins)
  client -> {"op": "cancel"}
  server -> binary: u32 header length | JSON header | pad to 4 | payload;  {"op": "error", "rid", "message"}
Every route answers 403 unless the Host header names this server (localhost, 127.0.0.1, [::1], the --host
address, --allow-host names): a DNS-rebinding page cannot pass it, whatever its Origin.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import signal
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import tornado.ioloop
import tornado.web
import tornado.websocket

from . import __version__
from .config import ConfigError
from .data import Dataset, Layer
from .overlay import kv, result
from .plugins import available_plugins
from .protocol import PROTOCOL
from .readers import available_readers

log = logging.getLogger("stemview")
WEB = Path(__file__).parent / "web"                     # the web client, built from frontend/ (npm run build)
NOT_BUILT = ("<!doctype html><title>stemview</title><p>stemview: the web client is not built (no "
             "<code>src/stemview/web/</code>). Build it with <code>npm --prefix frontend ci &amp;&amp; npm --prefix "
             "frontend run build</code>, or install stemview from a wheel.</p>")
DP_POOL = ThreadPoolExecutor(4, thread_name_prefix="dp")
VIRT_POOL = ThreadPoolExecutor(1, thread_name_prefix="virtual")     # one numba parallel kernel at a time
TRUSTED_ORIGINS = {"tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"}   # Tauri shell
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
MAX_DETECTORS = 8                       # virtual images per request
DP_DTYPES = ("u2",)                     # DP value types a client may accept in hello besides f4
WS_COMPRESSION = {"compression_level": 1, "mem_level": 8}    # permessage-deflate: ~3x smaller DPs, ~1-10 ms
CLOSE_PROTOCOL = 4001                   # WebSocket close code: client and server speak different protocols


def host_name(header) -> str:
    """Host header 'name:port', '[v6]:port' or 'name' -> lower-case name without port and brackets."""
    h = (header or "").strip().lower()
    if h.startswith("["):
        return h[1:h.index("]")] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def host_allowlist(listen_host=None, extra=()) -> frozenset:
    """Host names the server answers to: loopback names, the listen address unless it is a wildcard, `extra`."""
    names = set(LOCAL_HOSTS) | {host_name(x) for x in extra}
    if listen_host and listen_host not in ("0.0.0.0", "::", "*"):
        names.add(host_name(listen_host if not listen_host.count(":") > 1 else f"[{listen_host}]"))
    return frozenset(names)


class HostCheck:
    """Mixin for every handler: 403 unless the Host header is on the allow-list (DNS-rebinding guard)."""

    def prepare(self):
        if host_name(self.request.headers.get("Host")) not in self.settings["allowed_hosts"]:
            raise tornado.web.HTTPError(403, "unexpected Host header %r", self.request.headers.get("Host"))


def pack(header: dict, payload: bytes = b"") -> bytes:
    h = json.dumps(header, allow_nan=False, default=float).encode()
    pad = (-(4 + len(h))) % 4
    return struct.pack("<I", len(h) + pad) + h + b" " * pad + payload


def jsonable(o):
    """Plain JSON values: numpy scalars / arrays -> Python numbers / lists, non-finite floats -> None (JSON has no
    NaN; plugin results go through here so a stray NaN cannot make pack() fail)."""
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def dp_values(v: np.ndarray, accept=()) -> tuple[str, bytes]:
    """DP pixel values as payload bytes: "u2" (uint16) when the client accepts it and every value is a whole
    number in 0..65535 (DPs without inpainting: counts), else "f4" (float32)."""
    if "u2" in accept and (v.size == 0 or (v.min() >= 0 and v.max() <= 65535 and np.array_equal(v, np.floor(v)))):
        return "u2", v.astype("<u2").tobytes()
    return "f4", v.astype("<f4").tobytes()


def finite_range(a):
    v = a[np.isfinite(a)]
    if v.size == 0:
        return [0.0, 1.0]
    lo, hi = np.percentile(v, [0.5, 99.5])
    return [float(lo), float(hi)]


def _num(det, key, default=None):
    v = det.get(key, default)
    if v is None:
        raise ValueError(f"{det['kind']} detector needs {key!r}")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"detector {key!r} must be a number, got {v!r}")
    return v


def normalize_detector(det, ds: Dataset) -> dict:
    """Check a detector description up front and fill in the defaults (ring: r0 = 0; ring / disk: centre =
    DP centre), so that errors are reported before computing and describe() sees every key."""
    if not isinstance(det, dict):
        raise ValueError(f"detector must be an object, got {det!r}")
    kind = det.get("kind")
    if kind in ("ring", "disk"):
        out = dict(kind=kind, cy=_num(det, "cy", float(ds.centre[0])), cx=_num(det, "cx", float(ds.centre[1])),
                   r1=_num(det, "r1"))
        if kind == "ring":
            out["r0"] = _num(det, "r0", 0)
        return out
    if kind == "rect":
        return dict(kind=kind, **{k: _num(det, k) for k in ("y0", "y1", "x0", "x1")})
    if kind == "spots":
        pts = det.get("points")
        if not isinstance(pts, list) or not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in pts):
            raise ValueError("spots detector needs 'points': a list of [y, x]")
        return dict(kind=kind, points=[[_num({"kind": kind, "p": v}, "p") for v in p] for p in pts], r=_num(det, "r"))
    raise ValueError(f"unknown detector {kind}")


def detector_weight(det, ds: Dataset):
    """Detector shape -> float32 weight (sy, sx) in the frame-0 detector."""
    det = normalize_detector(det, ds)
    sy, sx = ds.sig_shape
    yy, xx = np.mgrid[:sy, :sx]
    kind = det["kind"]
    if kind in ("ring", "disk"):
        r = np.hypot(yy - det["cy"], xx - det["cx"])
        r0 = det["r0"] if kind == "ring" else 0
        return ((r >= r0) & (r < det["r1"])).astype(np.float32)
    if kind == "rect":
        w = np.zeros((sy, sx), np.float32)
        w[max(int(det["y0"]), 0):int(det["y1"]), max(int(det["x0"]), 0):int(det["x1"])] = 1
        return w
    w = np.zeros((sy, sx), bool)            # spots: disks of radius r around a list of points
    for cy, cx in det["points"]:
        w |= np.hypot(yy - cy, xx - cx) < det["r"]
    return w.astype(np.float32)


def request_detectors(req, ds) -> list[dict]:
    """The normalized detectors of a virtual request: `det` (one) or `dets` (1 to MAX_DETECTORS)."""
    if "dets" not in req:
        return [normalize_detector(req["det"], ds)]
    if "det" in req:
        raise ValueError("give 'det' or 'dets', not both")
    dets = req["dets"]
    if not isinstance(dets, list) or not 1 <= len(dets) <= MAX_DETECTORS:
        raise ValueError(f"'dets' must be a list of 1 to {MAX_DETECTORS} detectors")
    return [normalize_detector(d, ds) for d in dets]


def plugin_result(ds: Dataset, y0, y1, x0, x1):
    """Merged plugin result for a grid rectangle (point() for one pixel, region() for more), JSON-ready. A failing
    plugin does not cost the user the DP: its error is shown as a note in the info panel."""
    try:
        r = ds.point(y0, x0) if (y1 - y0) * (x1 - x0) == 1 else ds.region(y0, y1, x0, x1)
        return jsonable(r)
    except Exception as e:                    # noqa: BLE001
        log.exception("%s: plugin result for y %d:%d, x %d:%d failed", ds.id, y0, y1, x0, x1)
        return result(tables=[kv("plugin error", [], note=f"{type(e).__name__}: {e}")])


def describe(det, ds):
    det = normalize_detector(det, ds)
    k = det["kind"]
    if k == "ring":
        s = f"ring {det['r0']:.0f}-{det['r1']:.0f} px"
        if ds.mrad_per_px:
            s += f" ({det['r0'] * ds.mrad_per_px:.0f}-{det['r1'] * ds.mrad_per_px:.0f} mrad)"
        return s
    if k == "disk":
        return f"disk r {det['r1']:.0f} px @({det['cy']:.0f},{det['cx']:.0f})"
    if k == "rect":
        return f"rect y{det['y0']:.0f}-{det['y1']:.0f} x{det['x0']:.0f}-{det['x1']:.0f}"
    return f"{len(det['points'])} disks r {det['r']:.0f}"


class Base(HostCheck, tornado.web.RequestHandler):
    def initialize(self, datasets, cache=None):
        self.datasets = datasets

    def ds(self, did):
        if did not in self.datasets:
            raise tornado.web.HTTPError(404)
        return self.datasets[did]

    def write_json(self, obj):
        self.set_header("Content-Type", "application/json; charset=UTF-8")
        self.write(json.dumps(jsonable(obj), allow_nan=False))


class IndexHandler(Base):
    def get(self):
        self.set_header("Cache-Control", "no-cache")           # always the index of the installed client
        index = WEB / "index.html"
        if not index.is_file():
            self.set_status(503)
            self.write(NOT_BUILT)
            return
        self.write(index.read_bytes())


class InfoHandler(Base):
    def get(self):
        self.write_json(dict(name="stemview", version=__version__, protocol=PROTOCOL, readers=available_readers(),
                             plugins=available_plugins()))


class DatasetsHandler(Base):
    def get(self):
        self.write_json([d.meta() for d in self.datasets.values()])


class LayerHandler(Base):
    def get(self, did, lid):
        ds = self.ds(did)
        if lid not in ds.layers:
            raise tornado.web.HTTPError(404)
        a = ds.layers[lid].array()
        self.set_header("Content-Type", "application/octet-stream")
        self.set_header("X-Shape", json.dumps(list(a.shape)))
        self.set_header("X-Range", json.dumps(finite_range(a)))
        self.write(np.nan_to_num(a, nan=np.nan).astype("<f4").tobytes())


class DetectorHandler(Base):
    def get(self, did):
        ds = self.ds(did)
        pac = ds.pacbed if ds.pacbed is not None else np.zeros(ds.sig_shape, np.float32)
        self.set_header("Content-Type", "application/octet-stream")
        self.write(pac.astype("<f4").tobytes() + ds.correction.codes().tobytes())


class OverlayHandler(Base):
    def get(self, did):
        self.write_json(self.ds(did).static_overlay())


class WS(HostCheck, tornado.websocket.WebSocketHandler):
    def initialize(self, datasets, cache=None):
        self.datasets = datasets
        self.cache = cache                    # VirtualCache or None

    def open(self, did):
        if did not in self.datasets:
            self.close(4004, "unknown dataset"); return
        self.dsobj: Dataset = self.datasets[did]
        self.loop = tornado.ioloop.IOLoop.current()
        self.virt_gen = 0
        self.accept: frozenset = frozenset()      # DP value types besides f4 the client accepts (hello)

    def get_compression_options(self):
        return WS_COMPRESSION                     # negotiated with clients that offer permessage-deflate

    def check_origin(self, origin):
        """Only pages served by this server (Origin host:port == Host) and the desktop shell may connect, so other
        web pages in the user's browser cannot drive it (the Host allow-list covers DNS rebinding, where Origin
        and Host agree). Clients that send no Origin (scripts, native apps) are let through by tornado."""
        if origin in TRUSTED_ORIGINS:
            return True
        host = self.request.headers.get("Host", "")
        return bool(host) and urlparse(origin).netloc.lower() == host.lower()

    async def on_message(self, msg):
        req = None
        try:
            req = json.loads(msg)
            if not isinstance(req, dict):
                raise ValueError("a request must be a JSON object")
            if req["op"] == "hello":
                self.hello(req)
            elif req["op"] == "dp":
                await self.handle_dp(req)
            elif req["op"] == "virtual":
                self.virt_gen += 1
                asyncio.ensure_future(self.handle_virtual(req, self.virt_gen))
            elif req["op"] == "cancel":
                self.virt_gen += 1
        except Exception as e:            # report to the client instead of dropping the socket
            log.exception("request failed")
            self.error(req, e)

    def error(self, req, e):
        self.safe_write(pack(dict(op="error", rid=req.get("rid") if isinstance(req, dict) else None,
                                  message=e if isinstance(e, str) else f"{type(e).__name__}: {e}")))

    def safe_write(self, data):
        try:
            self.write_message(data, binary=True)
        except tornado.websocket.WebSocketClosedError:
            pass

    def hello(self, req):
        """Protocol handshake (optional for clients): hello back, or an error and close 4001 on a mismatch."""
        p = req.get("protocol")
        if type(p) is not int or p != PROTOCOL:
            log.warning("%s: closing a WebSocket that speaks protocol %r (server: %d)", self.dsobj.id, p, PROTOCOL)
            self.error(req, f"protocol mismatch: the client speaks protocol {p!r}, this server (stemview "
                            f"{__version__}) speaks protocol {PROTOCOL}")
            self.close(CLOSE_PROTOCOL, "protocol mismatch")
            return
        acc = req.get("accept")
        self.accept = frozenset(a for a in acc if a in DP_DTYPES) if isinstance(acc, list) else frozenset()
        self.safe_write(pack(dict(op="hello", protocol=PROTOCOL, version=__version__, accept=sorted(self.accept))))

    async def handle_dp(self, req):
        ds = self.dsobj
        ny, nx = ds.shape
        y0 = int(np.clip(req["y0"], 0, ny - 1)); x0 = int(np.clip(req["x0"], 0, nx - 1))
        y1 = int(np.clip(req.get("y1", y0 + 1), y0 + 1, ny)); x1 = int(np.clip(req.get("x1", x0 + 1), x0 + 1, nx))
        poses = req.get("poses")
        t0 = time.perf_counter()
        dp = self.loop.run_in_executor(DP_POOL, ds.dp, y0, y1, x0, x1, poses, req.get("inpaint", True))
        res = self.loop.run_in_executor(DP_POOL, plugin_result, ds, y0, y1, x0, x1)       # in parallel
        img, n = await dp
        res = await res
        flat = img.ravel()
        nz = np.flatnonzero(flat)
        hdr = dict(op="dp", rid=req.get("rid"), y0=y0, y1=y1, x0=x0, x1=x1, n=n, total=float(flat.sum()),
                   max=float(flat.max()), ms=round((time.perf_counter() - t0) * 1e3, 1), result=res)
        if len(nz) < ds.n_sig // 2:
            hdr["enc"] = "sparse"; hdr["nnz"] = int(len(nz))
            hdr["dtype"], values = dp_values(flat[nz], self.accept)
            payload = nz.astype("<u4").tobytes() + values
        else:
            hdr["enc"] = "dense"
            hdr["dtype"], payload = dp_values(flat, self.accept)
        self.safe_write(pack(hdr, payload))

    async def handle_virtual(self, req, gen):
        try:                                  # runs detached (ensure_future): report errors here
            await self._virtual(req, gen)
        except Exception as e:
            log.exception("virtual image failed")
            self.error(req, e)

    async def _virtual(self, req, gen):
        ds = self.dsobj
        dets = request_detectors(req, ds)                 # bad detectors fail before any computing
        w = np.stack([detector_weight(d, ds) for d in dets])            # (K, sy, sx): one pass over the data
        labels = [f"virtual: {describe(d, ds)}" for d in dets]
        K, (ny, nx) = len(dets), ds.shape
        inpaint = req.get("inpaint", True)
        last = [0.0]
        t0 = time.perf_counter()

        def cancelled():
            return gen != self.virt_gen

        def frame(img, done, **extra):
            return dict(op="virtual", rid=req.get("rid"), k=K, done=int(done), total=ny, final=False,
                        shape=[ny, nx], ranges=[finite_range(a[:done]) for a in img], **extra)

        def progress(img, done):                          # img (K, ny, nx), rows below `done` not computed yet
            now = time.perf_counter()
            if now - last[0] < 0.7 and done < ny:
                return
            last[0] = now
            snap = img.copy()
            self.loop.add_callback(self.safe_write, pack(frame(snap, done), snap.astype("<f4").tobytes()))

        def compute():
            key = img = None
            if self.cache is not None:                    # a cache problem never fails the request
                try:
                    key = ds.virtual_key(w, inpaint)
                    img = self.cache.get(key)
                except Exception:                         # noqa: BLE001
                    log.warning("%s: virtual cache lookup failed", ds.id, exc_info=True)
                if img is not None and K == 1 and img.shape == (ny, nx):
                    img = img[None]                       # single images are stored (ny, nx), as in M1
                if img is not None and (img.shape != (K, ny, nx) or img.dtype != np.float32):
                    log.warning("%s: ignoring a cached image of shape %s", ds.id, img.shape)
                    img = None
                if img is not None:
                    log.info("%s: %s from the disk cache", ds.id, "; ".join(labels))
                    return img
            img = ds.virtual(w, inpaint, cancel=cancelled, progress=progress)
            if img is not None and key is not None:
                try:
                    self.cache.put(key, img[0] if K == 1 else img)
                except Exception:                         # noqa: BLE001
                    log.warning("%s: virtual cache store failed", ds.id, exc_info=True)
            return img

        img = await self.loop.run_in_executor(VIRT_POOL, compute)
        if img is None or cancelled():
            return
        stamp, lids = int(time.time() * 1000), []
        for j, (label, a) in enumerate(zip(labels, img)):
            while f"virtual_{stamp}_{j}" in ds.layers:   # session layers are shared by every client
                stamp += 1
            lids.append(f"virtual_{stamp}_{j}")
            ds.add_layer(lids[-1], Layer(label, "virtual", (lambda a=a: a), "gray"))
        hdr = frame(img, ny, layers=lids, names=labels, seconds=round(time.perf_counter() - t0, 1))
        hdr["final"] = True
        self.safe_write(pack(hdr, img.astype("<f4").tobytes()))


class AssetStatic(HostCheck, tornado.web.StaticFileHandler):
    """Built client assets: file names carry a content hash, so they can be cached for good."""

    def set_extra_headers(self, path):
        self.set_header("Cache-Control", "public, max-age=31536000, immutable")


def make_app(datasets, cache=None, allowed_hosts=None):
    """`allowed_hosts`: Host names to answer (default: host_allowlist(), the loopback names)."""
    kw = dict(datasets=datasets, cache=cache)
    d = r"/api/v1/datasets/([^/]+)"
    return tornado.web.Application([
        (r"/", IndexHandler, kw),
        (r"/api/v1/info/?", InfoHandler, kw),
        (r"/api/v1/datasets/?", DatasetsHandler, kw),
        (d + r"/layers/([^/]+)/?", LayerHandler, kw),
        (d + r"/detector/?", DetectorHandler, kw),
        (d + r"/overlay/?", OverlayHandler, kw),
        (d + r"/ws/?", WS, kw),
        (r"/assets/(.*)", AssetStatic, {"path": str(WEB / "assets")}),
    ], websocket_max_message_size=1 << 20, compress_response=True,
        allowed_hosts=host_allowlist() if allowed_hosts is None else frozenset(allowed_hosts))


def warmup(datasets):
    """Let readers prepare their kernels (readers with a warmup() method, e.g. raw_csr compiles its numba kernels
    on a tiny in-memory scan; others are skipped) so the first virtual image is not delayed. A dataset whose
    kernels fail is logged and removed from `datasets`, like a dataset that fails to load."""
    for did, ds in list(datasets.items()):
        try:
            for r in ds.poses:
                if callable(getattr(r, "warmup", None)):
                    r.warmup()
        except Exception as e:                 # noqa: BLE001  one bad dataset must not stop the others
            log.error("skipped: %s: its reader kernels failed: %s: %s", ds.cfg.origin, type(e).__name__, e,
                      exc_info=True)
            del datasets[did]
    return datasets


def load_datasets(configs) -> dict:
    """Dataset per config; a dataset that fails to load is logged and skipped."""
    datasets = {}
    for c in configs:
        t0 = time.time()
        try:
            d = Dataset(c)
        except Exception as e:                 # noqa: BLE001  one bad dataset must not stop the others
            if isinstance(e, ConfigError):
                log.error("skipped: %s", e)
            else:
                log.error("skipped: %s: %s: %s", getattr(c, "origin", c), type(e).__name__, e, exc_info=True)
            continue
        if d.id in datasets:
            log.error("skipped: %s: duplicate dataset id %r", d.cfg.origin, d.id)
            continue
        datasets[d.id] = d
        log.info("loaded %s (%s, %d poses, detector %dx%d) in %.1fs", d.id, d.shape, d.n_poses, *d.sig_shape,
                 time.time() - t0)
    return datasets


def serve(cfg_list, host, port, cache=None, allow_hosts=(), on_ready=None):
    """Load, listen and run until stopped. `on_ready()` is called once the server listens. SIGTERM stops the
    event loop, so that serve() returns normally (pid files are removed by the caller)."""
    datasets = warmup(load_datasets(cfg_list))
    if not datasets:
        raise ConfigError("no dataset could be loaded")
    hosts = host_allowlist(host, allow_hosts)
    app = make_app(datasets, cache, hosts)
    app.listen(port, address=host)
    log.info("stemview at http://%s:%d/ (%d datasets; answers to Host %s)", host, port, len(datasets),
             ", ".join(sorted(hosts)))
    loop = tornado.ioloop.IOLoop.current()

    def terminate():
        log.info("SIGTERM: stopping")
        loop.stop()
    try:
        loop.asyncio_loop.add_signal_handler(signal.SIGTERM, terminate)
    except (NotImplementedError, RuntimeError, AttributeError):    # not the main thread / no signal support
        pass
    if on_ready is not None:
        on_ready()
    loop.start()
