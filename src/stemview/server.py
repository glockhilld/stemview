"""stemview web server: tornado REST + WebSocket, and the web client. Wire format: docs/protocol-v1.md.

  GET /                                      -> the web client (src/stemview/web/, built from frontend/)
  GET /assets/<file>                         -> its scripts, styles and workers (content-hashed names)
REST (a trailing slash is optional on every route)
  GET /api/v1/info                           -> {"name", "version", "protocol", "readers", "plugins"}
  GET /api/v1/datasets/                      -> [meta, ...]
  GET /api/v1/datasets/<id>/layers/<layer>   -> float32 image (headers X-Shape, X-Range)
  GET /api/v1/datasets/<id>/detector         -> float32 mean pattern + uint8 mask (1 = inpainted, 2 = beam
                                                stop); headers X-Frames, X-Fit, X-Detectors
  GET /api/v1/datasets/<id>/overlay          -> [prim, ...] static overlay primitives of all plugins
WebSocket /api/v1/datasets/<id>/ws           (same-origin browsers, the Tauri shell, and clients without Origin)
  client -> {"op": "hello", "protocol", "accept": ["u2"]?}  -> hello (+ accepted DP dtypes), or error + close 4001
  client -> {"op": "dp", "rid", "y0", "y1", "x0", "x1", "poses": null|[k..], "inpaint": bool, "reduce"?, "mask"?}
  client -> {"op": "virtual", "rid", "det": {...} | "dets": [{...}, ...] | "com": {...}, "inpaint": bool, "preview"?,
            "keep"?}   (latest request wins)
  client -> {"op": "cancel"} | {"op": "keep", "rid", "image"} | {"op": "drop", "rid", "layer"}
  client -> {"op": "calib", "rid", "set": {...}}
  server -> binary: u32 header length | JSON header | pad to 4 | payload;  {"op": "error", "rid", "message"}
Every route answers 403 unless the Host header names this server (localhost, 127.0.0.1, [::1], the --host
address, --allow-host names): a DNS-rebinding page cannot pass it, whatever its Origin.
"""
from __future__ import annotations

import asyncio
import base64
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
from .com import com_request
from .config import ConfigError
from .data import Dataset, Layer
from .detectors import describe, detector_weight, request_detectors
from .plugins import available_plugins
from .protocol import PROTOCOL, jsonable
from .readers import available_readers

log = logging.getLogger("stemview")
WEB = Path(__file__).parent / "web"                     # the web client, built from frontend/ (npm run build)
NOT_BUILT = ("<!doctype html><title>stemview</title><p>stemview: the web client is not built (no "
             "<code>src/stemview/web/</code>). Build it with <code>npm --prefix frontend ci &amp;&amp; npm --prefix "
             "frontend run build</code>, or install stemview from a wheel.</p>")
DP_POOL = ThreadPoolExecutor(4, thread_name_prefix="dp")
OVERVIEW_POOL = ThreadPoolExecutor(1, thread_name_prefix="overview")    # reads data; waiting for it must not stop DPs
VIRT_POOL = ThreadPoolExecutor(1, thread_name_prefix="virtual")     # one numba parallel kernel at a time
TRUSTED_ORIGINS = {"tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"}   # Tauri shell
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
DP_DTYPES = ("u2",)                     # DP value types a client may accept in hello besides f4
WS_COMPRESSION = {"compression_level": 1, "mem_level": 8}    # permessage-deflate: ~3x smaller DPs, ~1-10 ms
PREVIEW_MS = 50                         # a preview takes the finest grid it can compute in about this time
PREVIEW_LINES = 64                      # ... but no coarser than this many rows / columns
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
    async def get(self, did, lid):
        ds = self.ds(did)
        if lid not in ds.layers:
            raise tornado.web.HTTPError(404)
        a = await asyncio.get_running_loop().run_in_executor(DP_POOL, ds.layers[lid].array)    # may compute or read
        self.set_header("Content-Type", "application/octet-stream")
        self.set_header("X-Shape", json.dumps(list(a.shape)))
        self.set_header("X-Range", json.dumps(ds.layers[lid].range or finite_range(a)))
        self.write(np.nan_to_num(a, nan=np.nan).astype("<f4").tobytes())


class DetectorHandler(Base):
    async def get(self, did):
        ds = self.ds(did)
        ov = await asyncio.get_running_loop().run_in_executor(OVERVIEW_POOL, ds.overview)    # reads data the first time
        self.set_header("Content-Type", "application/octet-stream")
        for name, value in (("X-Frames", ov.frames), ("X-Fit", ov.fit), ("X-Detectors", ov.detectors)):
            self.set_header(name, json.dumps(jsonable(value)))
        self.write(ov.pattern.astype("<f4").tobytes() + ds.correction.codes().tobytes())


class OverlayHandler(Base):
    def get(self, did):
        self.write_json(self.ds(did).static_overlay())


class WS(HostCheck, tornado.websocket.WebSocketHandler):
    everyone: set = set()                         # open connections, of all datasets

    def initialize(self, datasets, cache=None):
        self.datasets = datasets
        self.cache = cache                    # VirtualCache or None

    def open(self, did):
        if did not in self.datasets:
            self.close(4004, "unknown dataset"); return
        self.dsobj: Dataset = self.datasets[did]
        self.loop = tornado.ioloop.IOLoop.current()
        self.virt_gen = 0
        self.step = max(1, round(math.sqrt(self.dsobj.shape[0] * self.dsobj.shape[1]) / 128))    # of the next preview
        self.last = None                          # (rid, info, images) of the last finished virtual request, for keep
        self.accept: frozenset = frozenset()      # DP value types besides f4 the client accepts (hello)
        self.everyone.add(self)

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

    def on_close(self):
        self.virt_gen = getattr(self, "virt_gen", 0) + 1       # nobody waits for the running image any more
        self.last = None
        self.everyone.discard(self)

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
                self.last = None
                asyncio.ensure_future(self.handle_virtual(req, self.virt_gen))
            elif req["op"] == "cancel":
                self.virt_gen += 1
            elif req["op"] == "keep":
                if self.last is None or req.get("image", self.last[0]) != self.last[0]:
                    raise ValueError("no finished virtual image to keep")            # or a newer one took its place
                self.safe_write(pack(dict(op="kept", rid=req.get("rid"), layers=self.keep(*self.last[1:]),
                                          names=self.last[1]["names"], display=self.last[1]["display"])))
            elif req["op"] == "drop":
                lid = req["layer"]
                if not getattr(self.dsobj.layers.get(lid), "session", False):
                    raise ValueError(f"{lid!r} is not a kept virtual image")
                del self.dsobj.layers[lid]
                self.safe_write(pack(dict(op="dropped", rid=req.get("rid"), layer=lid)))
            elif req["op"] == "calib":
                if not isinstance(req.get("set"), dict):
                    raise ValueError("calib needs 'set': the values to change")
                self.dsobj.calibrate(**req["set"])
                for ws in [w for w in self.everyone if w.dsobj is self.dsobj]:       # other windows show it as well
                    ws.safe_write(pack(dict(op="calib", rid=req.get("rid") if ws is self else None,
                                            calib=self.dsobj.meta()["calib"])))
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
        self.safe_write(pack(dict(op="hello", protocol=PROTOCOL, version=__version__, accept=sorted(self.accept),
                                  calib=self.dsobj.meta()["calib"])))

    async def handle_dp(self, req):
        ds = self.dsobj
        ny, nx = ds.shape
        y0 = int(np.clip(req["y0"], 0, ny - 1)); x0 = int(np.clip(req["x0"], 0, nx - 1))
        y1 = int(np.clip(req.get("y1", y0 + 1), y0 + 1, ny)); x1 = int(np.clip(req.get("x1", x0 + 1), x0 + 1, nx))
        poses = req.get("poses")
        inpaint, op, pick = req.get("inpaint", True), req.get("reduce", "sum"), None
        if "mask" in req:                         # one bit per position of the rectangle as given, row by row
            shape = (req["y1"] - req["y0"], req["x1"] - req["x0"])
            if shape != (y1 - y0, x1 - x0):
                raise ValueError("a mask needs a rectangle inside the grid")
            bits = np.frombuffer(base64.b64decode(req["mask"], validate=True), np.uint8)
            if len(bits) != -(-shape[0] * shape[1] // 8):
                raise ValueError(f"mask: {len(bits)} bytes for {shape[0]} x {shape[1]} positions")
            pick = np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)
        elif op != "sum":
            pick = np.ones((y1 - y0, x1 - x0), bool)
        t0 = time.perf_counter()
        dp = self.loop.run_in_executor(DP_POOL, *((ds.dp, y0, y1, x0, x1, poses, inpaint) if pick is None else
                                                  (ds.dp_where, pick, y0, x0, poses, inpaint, op)))
        res = asyncio.sleep(0) if "mask" in req else self.loop.run_in_executor(DP_POOL, ds.result, y0, y1, x0, x1)
        img, n = await dp
        res = await res
        flat = img.ravel()
        nz = np.flatnonzero(flat)
        ok = flat[np.isfinite(flat)]                  # a broken detector pixel may be NaN
        hdr = dict(op="dp", rid=req.get("rid"), y0=y0, y1=y1, x0=x0, x1=x1, n=n, total=float(ok.sum()),
                   max=float(ok.max(initial=0)), ms=round((time.perf_counter() - t0) * 1e3, 1), result=res)
        if len(nz) < ds.n_sig // 2:
            hdr["enc"] = "sparse"; hdr["nnz"] = int(len(nz))
            hdr["dtype"], values = dp_values(flat[nz], self.accept)
            payload = nz.astype("<u4").tobytes() + values
        else:
            hdr["enc"] = "dense"
            hdr["dtype"], payload = dp_values(flat, self.accept)
        self.safe_write(pack(hdr, payload))

    def keep(self, info, imgs) -> list[str]:
        """Virtual images -> session layers, listed for every client of the dataset until dropped; their ids."""
        ds, stamp, lids = self.dsobj, int(time.time() * 1000), []
        for j, (name, d, a) in enumerate(zip(info["names"], info["display"], imgs)):
            while f"virtual_{stamp}_{j}" in ds.layers:
                stamp += 1
            lids.append(f"virtual_{stamp}_{j}")
            ds.add_layer(lids[-1], Layer(name, "virtual", (lambda a=a: a), **d, session=True))
        return lids

    async def handle_virtual(self, req, gen):
        try:                                  # runs detached (ensure_future): report errors here
            await self._virtual(req, gen)
        except Exception as e:
            log.exception("virtual image failed")
            self.error(req, e)

    async def _virtual(self, req, gen):
        ds, (ny, nx) = self.dsobj, self.dsobj.shape
        inpaint, preview = req.get("inpaint", True), bool(req.get("preview"))
        last, t0 = [0.0], time.perf_counter()

        def cancelled():
            return gen != self.virt_gen

        # Both kinds of request give compute(progress, step) -> (images, info, cached), images None if cancelled; info:
        # "names" and "display" per image, and whatever else goes into the header. `step`: a preview, info has its
        # "step". progress(part, done): part() -> (images, info) so far.
        if "com" in req:
            com = com_request(req["com"], ds)                       # bad requests fail before any computing

            def compute(progress=None, step=None):
                c, cached = ds.com(com, inpaint, self.cache, cancelled, step=step,
                                   progress=progress and (lambda part, done: progress(lambda: part.maps(com), done)))
                if c is None:
                    return None, None, False
                if step is None:
                    c.check(com)
                img, info = c.maps(com)
                return img, info if step is None else dict(info, step=c.step), cached
        else:
            dets = request_detectors(req, ds)
            info = dict(names=[f"virtual: {describe(d, ds)}" for d in dets],
                        display=[dict(cmap="gray", symmetric=False, unit="counts", range=None)] * len(dets))

            def compute(progress=None, step=None):                  # all detectors in one pass over the data
                w = np.stack([detector_weight(d, ds) for d in dets])
                if step is not None:
                    return ds.stack.preview(w.reshape(len(w), -1), inpaint, step), dict(info, step=step), False
                img, cached = ds.virtual_cached(w, inpaint, self.cache, cancelled,
                                                progress and (lambda part, done: progress(lambda: (part, info), done)))
                return img, info, cached

        def frame(img, info, done, **extra):
            return dict(dict(op="virtual", rid=req.get("rid"), k=len(img), done=int(done), total=ny, final=False,
                             shape=[ny, nx], ranges=[d["range"] or finite_range(a[:done])
                                                     for a, d in zip(img, info["display"])]), **info, **extra)

        if preview:
            step = self.step

            def coarse():
                if cancelled():
                    return None
                t = time.perf_counter()
                img, info, known = compute(step=step)
                ms = (time.perf_counter() - t) * 1e3
                hdr = dict(frame(img, info, len(img[0])), done=ny, final=True, preview=True, seconds=round(ms / 1e3, 4))
                return None if known else ms, pack(jsonable(hdr), img.astype("<f4").tobytes())
            res = await self.loop.run_in_executor(VIRT_POOL, coarse)
            if res is None or cancelled():
                return
            if res[0] is None:                            # made from sums in memory: says nothing about the data
                pass
            elif res[0] > PREVIEW_MS and step < min(ny, nx) / PREVIEW_LINES:
                self.step = step * 2
            elif res[0] < PREVIEW_MS / 5 and step > 1:    # half the step costs four times as much
                self.step = step // 2
            self.safe_write(res[1])
            return

        def progress(part, done):                         # (K, ny, nx), rows below `done` not computed yet
            now = time.perf_counter()
            if now - last[0] < 0.7 and done < ny:
                return
            img, info = part()
            snap = img.astype("<f4")                      # a copy: the image goes on being filled
            last[0] = time.perf_counter()
            self.loop.add_callback(self.safe_write, pack(jsonable(frame(snap, info, done)), snap.tobytes()))

        img, info, cached = await self.loop.run_in_executor(VIRT_POOL, compute, progress)
        if img is None or cancelled():
            return
        if cached:
            log.info("%s: %s: nothing read", ds.id, "; ".join(info["names"]))
        self.last = req.get("rid"), info, img
        hdr = frame(img, info, ny, seconds=round(time.perf_counter() - t0, 1))
        if req.get("keep", True):
            hdr["layers"] = self.keep(info, img)
        hdr["final"] = True
        self.safe_write(pack(jsonable(hdr), img.astype("<f4").tobytes()))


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
