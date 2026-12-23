"""Protocol v1 (docs/protocol-v1.md): versioned routes, /api/v1/info, the overlay route, the
WebSocket hello, plugin results in dp replies and multi-detector virtual images. Plugins are small fakes defined
here (the real spot_strain plugin has its own tests)."""
import asyncio
import json
import logging
import struct
import threading
import time

import numpy as np
import pytest
import tornado.httpclient
import tornado.httpserver
import tornado.testing
import tornado.websocket

import stemview
from stemview import overlay as ov
from stemview import server
from stemview.core import VirtualCache
from stemview.plugins import PluginBase, PluginContext, PluginOptions, available_plugins
from stemview.protocol import PROTOCOL
from stemview.readers import available_readers
from stemview.server import describe, detector_weight, finite_range, jsonable, make_app

SIG = 512


# --------------------------------------------------------------------------- fake plugins
class FakePlugin(PluginBase):
    """Every primitive kind, a kv and a keyed table per pixel, a region table, one preset detector."""
    type = "fake"

    def overlay_groups(self):
        return [dict(id="disks", visible=True), dict(id="labels", visible=False)]

    def static_overlay(self):
        return [ov.circle(250, 230, 9, group="disks", style="muted", dash=True),
                ov.marker(250, 228, "cross", group="disks", style="accent")]

    def point(self, gy, gx):
        prims = [ov.circle(200 + gy, 230, 6, group="disks", key=0), ov.circle(290, 220 + gx, 6, group="disks", key=1),
                 ov.vector(200, 230, 0.5, -0.25, group="disks", key=0), ov.label(200, 236, "0", group="labels", key=0)]
        tables = [ov.kv("at pixel", [ov.kv_row("gy", gy, digits=0), ov.kv_row("bad", float("nan"), "%", sigma=0.1)]),
                  ov.table("spots", [ov.column("#", digits=0), ov.column("|g|", "k", 1)],
                           [ov.row([0, 46.0], key=0), ov.row([1, np.float32(65.5)], key=1, style="muted", warn=[1])],
                           key_label="spot")]
        return ov.result(prims, tables)

    def region(self, gy0, gy1, gx0, gx1):
        return ov.result(tables=[ov.kv("region", [ov.kv_row("area", (gy1 - gy0) * (gx1 - gx0), "px", digits=0)])])

    def detectors(self):
        return [dict(name="fake spots", det=dict(kind="spots", points=[[200, 230], [290, 220]], r=6))]


class RawPlugin(PluginBase):
    """Hand-written result (no overlay builders): numpy scalars, arrays, NaN and inf must still reach the client."""
    type = "raw"

    def point(self, gy, gx):
        return dict(prims=[], tables=[dict(kind="kv", title="raw", note=None,
                                           rows=[dict(label="v", value=np.float64("nan"), unit="", digits=2),
                                                 dict(label="w", value=np.int64(3), unit="", digits=0),
                                                 dict(label="a", value=np.array([1.5, np.inf]), unit="")])])


class BrokenPlugin(PluginBase):
    type = "broken"

    def point(self, gy, gx):
        raise RuntimeError("no fit file")


def attach(ds, cls, pid=None):
    """Attach a fake plugin. The first call drops the configured plugins (the multi dataset has spot_strain), so
    each test sees only its fakes."""
    if not getattr(ds, "_fakes_only", False):
        ds.plugins, ds._fakes_only = [], True
    ctx = PluginContext(pid or cls.type, ds.shape, ds.sig_shape, ds.calib, lambda f: f"test: {f}")
    ds.plugins.append(cls(PluginOptions(), ctx))
    return ds


# --------------------------------------------------------------------------- helpers
def unpack(msg):
    assert isinstance(msg, bytes)
    (hlen,) = struct.unpack_from("<I", msg, 0)
    return json.loads(msg[4:4 + hlen].decode()), msg[4 + hlen:]


def run(datasets, fn, cache=None, timeout=30):
    """fn(base_url, http_client) against make_app(datasets, cache) on a free port."""
    async def main():
        sock, port = tornado.testing.bind_unused_port()
        srv = tornado.httpserver.HTTPServer(make_app(datasets, cache))
        srv.add_sockets([sock])
        client = tornado.httpclient.AsyncHTTPClient(force_instance=True)
        try:
            return await asyncio.wait_for(fn(f"http://127.0.0.1:{port}", client), timeout)
        finally:
            client.close()
            srv.stop()
            await srv.close_all_connections()
    return asyncio.run(main())


async def ws(base, did, path="/api/v1/datasets/{}/ws"):
    return await tornado.websocket.websocket_connect(base.replace("http://", "ws://") + path.format(did))


async def recv(conn, timeout=10.0):
    msg = await asyncio.wait_for(conn.read_message(), timeout)
    assert msg is not None, "connection closed"
    return unpack(msg)


async def ask(conn, req, timeout=10.0):
    await conn.write_message(json.dumps(req))
    return await recv(conn, timeout)


async def virtual(conn, req, timeout=30.0):
    """Send a virtual request, return every frame up to its final one."""
    await conn.write_message(json.dumps(req))
    msgs = []
    while not (msgs and msgs[-1][0].get("final")):
        msgs.append(await recv(conn, timeout))
    return msgs


def images(hdr, payload):
    return np.frombuffer(payload, "<f4").reshape(hdr["k"], *hdr["shape"])


# --------------------------------------------------------------------------- REST: routes, info
V1_GET = ["/api/v1/info", "/api/v1/datasets", "/api/v1/datasets/single/layers/total",
          "/api/v1/datasets/single/detector", "/api/v1/datasets/single/overlay"]

def test_trailing_slash_optional(make_ds):
    ds = attach(make_ds("single"), FakePlugin)

    async def go(base, client):
        return [(await client.fetch(base + p), await client.fetch(base + p + "/")) for p in V1_GET]
    for p, (a, b) in zip(V1_GET, run({"single": ds}, go)):
        assert a.code == b.code == 200 and a.body == b.body, p

    async def go_ws(base, client):
        out = []
        for path in ("/api/v1/datasets/{}/ws", "/api/v1/datasets/{}/ws/"):
            conn = await ws(base, "single", path)
            out.append(await ask(conn, dict(op="hello", protocol=PROTOCOL)))
            conn.close()
        return out
    a, b = run({"single": ds}, go_ws)
    assert a == b and a[0]["op"] == "hello"


@pytest.mark.parametrize("host,code", [("127.0.0.1:{port}", 200), ("localhost", 200), ("evil.example:{port}", 403),
                                       ("", 403)])
def test_host_checked_on_v1_routes(make_ds, host, code):
    async def go(base, client):
        port = base.rsplit(":", 1)[1]
        h = host.format(port=port)
        rs = [await client.fetch(base + p + s, headers={"Host": h}, raise_error=False)
              for p in V1_GET for s in ("", "/")]
        try:
            req = tornado.httpclient.HTTPRequest(base.replace("http://", "ws://") + "/api/v1/datasets/single/ws",
                                                 headers={"Host": h, "Origin": f"http://{h}"})
            (await tornado.websocket.websocket_connect(req)).close()
            ws_code = 101
        except tornado.httpclient.HTTPClientError as e:
            ws_code = e.code
        return [r.code for r in rs], ws_code
    codes, ws_code = run({"single": make_ds("single")}, go)
    assert codes == [code] * 2 * len(V1_GET)
    assert ws_code == (101 if code == 200 else 403)


def test_info(make_ds):
    async def go(base, client):
        return await client.fetch(base + "/api/v1/info")
    r = run({"single": make_ds("single")}, go)
    assert r.headers["Content-Type"].startswith("application/json")
    got = json.loads(r.body)
    assert got == dict(name="stemview", version=stemview.__version__, protocol=PROTOCOL,
                       readers=available_readers(), plugins=available_plugins())
    assert "raw_csr" in got["readers"] and got["readers"] == sorted(got["readers"])
    assert got["plugins"] == sorted(got["plugins"])


# --------------------------------------------------------------------------- overlay route + meta
def test_overlay_route(make_ds):
    with_plugin = attach(make_ds("single"), FakePlugin)
    two = attach(attach(make_ds("multi"), FakePlugin), FakePlugin, "fake2")

    async def go(base, client):
        return [json.loads((await client.fetch(f"{base}/api/v1/datasets/{d}/overlay")).body)
                for d in ("single", "multi", "bare")]
    single, multi, bare = run({"single": with_plugin, "multi": two, "bare": make_ds("bare")}, go)
    assert single == jsonable(with_plugin.static_overlay()) and len(single) == 2
    assert single[0] == dict(kind="circle", group="disks", style="muted", cy=250, cx=230, r=9, dash=True)
    assert multi == single + single                                     # plugins in order
    assert bare == []


def test_meta_lists_plugin_groups_and_presets(make_ds):
    ds = attach(make_ds("single"), FakePlugin)

    async def go(base, client):
        return json.loads((await client.fetch(base + "/api/v1/datasets/")).body)
    (meta,) = run({"single": ds}, go)
    assert meta["overlay_groups"] == [dict(id="disks", visible=True), dict(id="labels", visible=False)]
    assert meta["detectors"] == FakePlugin.detectors(None)
    assert meta["plugins"] == [dict(id="fake", type="fake")]
    assert meta["calib"]["mrad_per_px"] == 0.44 and meta["calib"]["centre"] == [250.0, 228.4]


# --------------------------------------------------------------------------- hello
def test_hello_ok(make_ds):
    async def go(base, client):
        conn = await ws(base, "single")
        hello = await ask(conn, dict(op="hello", protocol=PROTOCOL))
        dp = await ask(conn, dict(op="dp", rid=4, y0=0, x0=0))
        conn.close()
        return hello, dp
    ds = make_ds("single")
    (hh, hp), (dh, _) = run({"single": ds}, go)
    assert hh == dict(op="hello", protocol=PROTOCOL, version=stemview.__version__, accept=[], calib=ds.meta()["calib"]) and hp == b""
    assert dh["op"] == "dp" and dh["rid"] == 4


@pytest.mark.parametrize("hello", [dict(op="hello", protocol=PROTOCOL + 1), dict(op="hello", protocol=0),
                                   dict(op="hello", protocol=str(PROTOCOL)), dict(op="hello", protocol=True),
                                   dict(op="hello", protocol=float(PROTOCOL) + 0.5), dict(op="hello")])
def test_hello_mismatch_closes_4001(make_ds, hello):
    async def go(base, client):
        conn = await ws(base, "single")
        err = await ask(conn, hello)
        after = await asyncio.wait_for(conn.read_message(), 5)                # nothing more: closed
        return err, after, conn.close_code, conn.close_reason
    (eh, ep), after, code, reason = run({"single": make_ds("single")}, go)
    assert eh["op"] == "error" and eh["rid"] is None and ep == b""
    assert "protocol mismatch" in eh["message"] and f"speaks protocol {PROTOCOL}" in eh["message"]
    assert after is None and code == server.CLOSE_PROTOCOL == 4001 and reason == "protocol mismatch"


def test_no_hello_needed(make_ds):
    async def go(base, client):
        conn = await ws(base, "single")
        dp = await ask(conn, dict(op="dp", rid=2, y0=1, x0=1))
        msgs = await virtual(conn, dict(op="virtual", rid=3, det=dict(kind="disk", r1=10)))
        conn.close()
        return dp, msgs
    (dh, _), msgs = run({"single": make_ds("single")}, go)
    assert dh["op"] == "dp" and msgs[-1][0]["final"] is True


# --------------------------------------------------------------------------- dp result
def test_dp_result_point(make_ds):
    ds = attach(make_ds("single"), FakePlugin)

    async def go(base, client):
        conn = await ws(base, "single")
        r = await ask(conn, dict(op="dp", rid=1, y0=2, y1=3, x0=5, x1=6))
        conn.close()
        return r
    hdr, _ = run({"single": ds}, go)
    res = hdr["result"]
    assert res == jsonable(ds.point(2, 5))
    assert [p["kind"] for p in res["prims"]] == ["circle", "circle", "vector", "label"]
    assert res["prims"][0]["cy"] == 202 and res["prims"][1]["cx"] == 225 and res["prims"][0]["key"] == 0
    kvt, tab = res["tables"]
    assert kvt["rows"][0]["value"] == 2 and kvt["rows"][1]["value"] is None          # NaN -> null
    assert tab["key_label"] == "spot" and tab["rows"][1] == dict(key=1, cells=[1, 65.5], style="muted", warn=[1])


def test_dp_result_region_and_none(make_ds):
    ds = attach(make_ds("multi"), FakePlugin)
    bare = attach(make_ds("bare"), RawPlugin)                         # point() only: no region result

    async def go(base, client):
        out = []
        for did in ("multi", "bare"):
            conn = await ws(base, did)
            out.append(await ask(conn, dict(op="dp", rid=1, y0=1, y1=4, x0=2, x1=7)))
            conn.close()
        return out
    (mh, _), (bh, _) = run({"multi": ds, "bare": bare}, go)
    assert mh["result"] == dict(prims=[], tables=[ov.kv("region", [ov.kv_row("area", 15, "px", digits=0)])])
    assert mh["result"] == jsonable(ds.region(1, 4, 2, 7))
    assert bh["result"] is None


def test_dp_result_is_nan_safe(make_ds):
    ds = attach(attach(make_ds("bare"), RawPlugin), FakePlugin)

    async def go(base, client):
        conn = await ws(base, "bare")
        r = await ask(conn, dict(op="dp", rid=1, y0=0, x0=0))
        conn.close()
        return r
    hdr, _ = run({"bare": ds}, go)
    raw, *rest = hdr["result"]["tables"]
    assert [r["value"] for r in raw["rows"]] == [None, 3, [1.5, None]]
    assert [t["title"] for t in rest] == ["at pixel", "spots"]           # merged in plugin order


def test_dp_survives_a_failing_plugin(synth, make_ds):
    ds = attach(attach(make_ds("single"), BrokenPlugin), FakePlugin)

    async def go(base, client):
        conn = await ws(base, "single")
        r = await ask(conn, dict(op="dp", rid=7, y0=1, x0=1))
        conn.close()
        return r
    hdr, payload = run({"single": ds}, go)
    assert hdr["op"] == "dp" and hdr["rid"] == 7 and hdr["n"] == 1
    err, *rest = hdr["result"]["tables"]                 # the broken plugin's error, then the good plugin's tables
    assert err["title"] == "broken: error" and "RuntimeError: no fit file" in err["note"]
    assert [t["title"] for t in rest] == ["at pixel", "spots"] and len(hdr["result"]["prims"]) == 4


class MetaBrokenPlugin(PluginBase):
    type = "metabroken"

    def overlay_groups(self):
        raise KeyError("groups")

    def detectors(self):
        raise IndexError("p_ref")

    def static_overlay(self):
        raise RuntimeError("refs")


def test_a_failing_plugin_keeps_meta_and_overlay(synth, make_ds, caplog):
    """meta() and the static overlay skip a plugin whose methods raise; the other plugins still show, and the
    traceback is logged once per plugin and method."""
    ds = attach(attach(make_ds("single"), MetaBrokenPlugin), FakePlugin)

    async def go(base, client):
        out = []
        for _ in range(2):
            out.append(json.loads((await client.fetch(base + "/api/v1/datasets/")).body))
            out.append(json.loads((await client.fetch(base + "/api/v1/datasets/single/overlay")).body))
        return out
    with caplog.at_level("ERROR", logger="stemview"):
        (meta,), static, _, _ = run({"single": ds}, go)
    assert meta["overlay_groups"] == [dict(id="disks", visible=True), dict(id="labels", visible=False)]
    assert meta["detectors"] == FakePlugin.detectors(None) and static == jsonable(FakePlugin.static_overlay(None))
    assert sum("metabroken: detectors failed" in r.getMessage() for r in caplog.records) == 1


# --------------------------------------------------------------------------- multi-detector virtual images
DETS = [dict(kind="ring", r0=20, r1=60), dict(kind="disk", cy=240.5, cx=250.0, r1=12.25),
        dict(kind="spots", points=[[200, 230], [290, 220]], r=6), dict(kind="rect", y0=220, y1=250, x0=230, x1=260)]


def test_virtual_multi_equals_single(make_ds):
    ds = make_ds("multi")
    ny, nx = ds.shape

    async def go(base, client):
        conn = await ws(base, "multi")
        multi = await virtual(conn, dict(op="virtual", rid=1, dets=DETS, inpaint=True))
        singles = [(await virtual(conn, dict(op="virtual", rid=10 + j, det=d)))[-1] for j, d in enumerate(DETS)]
        fh = multi[-1][0]
        layers = [await client.fetch(f"{base}/api/v1/datasets/multi/layers/{lid}") for lid in fh["layers"]]
        listing = json.loads((await client.fetch(base + "/api/v1/datasets/")).body)
        conn.close()
        return multi, singles, layers, listing

    multi, singles, layers, listing = run({"multi": ds}, go)
    K = len(DETS)
    *progress, (fh, fp) = multi
    ref = ds.virtual(np.stack([detector_weight(d, ds) for d in DETS]))
    assert ref.shape == (K, ny, nx)
    for ph, pp in progress:
        assert set(ph) == {"op", "rid", "k", "done", "total", "final", "shape", "ranges", "names", "display"}
        assert ph["k"] == K and ph["final"] is False and ph["shape"] == [ny, nx] and len(ph["ranges"]) == K
        assert len(pp) == 4 * K * ny * nx
        assert np.array_equal(images(ph, pp)[:, :ph["done"]], ref[:, :ph["done"]])
    assert set(fh) == {"op", "rid", "k", "done", "total", "final", "shape", "ranges", "layers", "names", "display", "seconds"}
    assert fh["final"] is True and fh["k"] == K and fh["done"] == fh["total"] == ny and fh["rid"] == 1
    got = images(fh, fp)
    assert np.array_equal(got, ref)
    assert fh["ranges"] == [finite_range(a) for a in ref]
    assert fh["names"] == [f"virtual: {describe(d, ds)}" for d in DETS]
    for j, (sh, sp) in enumerate(singles):
        assert sh["k"] == 1 and np.array_equal(images(sh, sp)[0], got[j])

    # every image is a session layer: registered, listed in meta (group virtual) and served
    assert len(set(fh["layers"])) == K
    for lid, name, r, img in zip(fh["layers"], fh["names"], layers, got):
        assert ds.layers[lid].name == name and ds.layers[lid].group == "virtual"
        assert np.array_equal(np.frombuffer(r.body, "<f4").reshape(ny, nx), img)
    listed = {m["id"]: m for m in listing[0]["layers"]}
    for lid, name in zip(fh["layers"], fh["names"]):
        assert listed[lid] == dict(id=lid, name=name, group="virtual", cmap="gray", symmetric=False, unit="counts")


@pytest.mark.parametrize("req,text", [
    (dict(dets=[]), "'dets' must be a list of 1 to 8 detectors"),
    (dict(dets=[dict(kind="disk", r1=5)] * 9), "'dets' must be a list of 1 to 8 detectors"),
    (dict(dets=dict(kind="disk", r1=5)), "'dets' must be a list"),
    (dict(dets=[dict(kind="disk", r1=5), dict(kind="ring")]), "ring detector needs 'r1'"),
    (dict(det=dict(kind="disk", r1=5), dets=[dict(kind="disk", r1=5)]), "not both"),
])
def test_virtual_bad_dets_rejected_before_computing(make_ds, req, text):
    ds = make_ds("single")
    calls = []
    ds.virtual = lambda *a, **k: calls.append(a)                     # must never be reached

    async def go(base, client):
        conn = await ws(base, "single")
        err = await ask(conn, dict(op="virtual", rid=5, **req))
        ok = await ask(conn, dict(op="dp", rid=6, y0=0, x0=0))         # the socket stays usable
        conn.close()
        return err, ok
    (eh, ep), (oh, _) = run({"single": ds}, go)
    assert eh["op"] == "error" and eh["rid"] == 5 and text in eh["message"] and ep == b""
    assert oh["op"] == "dp" and not calls


def test_virtual_eight_detectors_accepted(make_ds):
    ds = make_ds("single")
    dets = [dict(kind="disk", r1=4 + 3 * j) for j in range(8)]

    async def go(base, client):
        conn = await ws(base, "single")
        msgs = await virtual(conn, dict(op="virtual", rid=1, dets=dets))
        conn.close()
        return msgs
    fh, fp = run({"single": ds}, go)[-1]
    assert fh["k"] == 8 and len(fh["layers"]) == 8
    assert np.array_equal(images(fh, fp), ds.virtual(np.stack([detector_weight(d, ds) for d in dets])))


def test_virtual_multi_disk_cache(make_ds, tmp_path):
    cache = VirtualCache(tmp_path / "cache")
    dets = DETS[:2]

    def once(dets):
        ds = make_ds("multi")

        async def go(base, client):
            conn = await ws(base, "multi")
            msgs = await virtual(conn, dict(op="virtual", rid=1, dets=dets))
            conn.close()
            return msgs
        return ds, run({"multi": ds}, go, cache)

    _, first = once(dets)
    assert len(first) == 2                                                  # computed: progress + final
    ds, again = once(dets)
    assert len(again) == 1                                                  # from the cache: final only
    (fh, fp), (f0, p0) = again[0], first[-1]
    assert fp == p0 and fh["ranges"] == f0["ranges"] and fh["names"] == f0["names"] and fh["k"] == 2
    assert all(lid in ds.layers for lid in fh["layers"])
    _, single = once(dets[:1])                                              # single images are stored (ny, nx)
    files = {p.name: np.load(p).shape for p in (tmp_path / "cache").glob("*.npy")}
    assert sorted(files.values()) == [(2, 6, 9), (6, 9)]


# --------------------------------------------------------------------------- u2 DP values, compression
def _dp_image(hdr, payload, sig):
    """Decode a dp frame of any dtype into float32 (sy, sx)."""
    vt = {"f4": "<f4", "u2": "<u2"}[hdr.get("dtype", "f4")]
    if hdr["enc"] == "sparse":
        nnz = hdr["nnz"]
        idx = np.frombuffer(payload[:4 * nnz], "<u4")
        img = np.zeros(sig[0] * sig[1], np.float32)
        img[idx] = np.frombuffer(payload[4 * nnz:], vt)
        assert len(payload) == (4 + np.dtype(vt).itemsize) * nnz
        return img.reshape(sig)
    return np.frombuffer(payload, vt).astype(np.float32).reshape(sig)


def test_hello_negotiates_u2_and_dp_values_are_exact(make_ds):
    """u2 only for a client that accepts it and a DP of whole numbers (no inpainting); same pixels either way."""
    ds = make_ds("multi")                      # has an inpainting matrix: inpainted DPs are fractional
    q = dict(op="dp", y0=1, y1=3, x0=2, x1=5)

    async def go(base, client):
        plain, u2 = await ws(base, "multi"), await ws(base, "multi")
        hello = await ask(u2, dict(op="hello", protocol=PROTOCOL, accept=["u2", "zz", 7]))
        out = [hello]
        for conn in (plain, u2):
            for inpaint in (False, True):
                out.append(await ask(conn, dict(q, rid=len(out), inpaint=inpaint)))
        plain.close(); u2.close()
        return out
    (hello, _), *frames = run({"multi": ds}, go)
    assert hello["accept"] == ["u2"]
    (p_raw, p_raw_b), (p_inp, p_inp_b), (u_raw, u_raw_b), (u_inp, u_inp_b) = frames
    assert [p_raw["dtype"], p_inp["dtype"], u_raw["dtype"], u_inp["dtype"]] == ["f4", "f4", "u2", "f4"]
    sig = ds.sig_shape
    assert np.array_equal(_dp_image(u_raw, u_raw_b, sig), _dp_image(p_raw, p_raw_b, sig))
    assert np.array_equal(_dp_image(u_raw, u_raw_b, sig), ds.dp(1, 3, 2, 5, None, False)[0])
    assert np.array_equal(_dp_image(u_inp, u_inp_b, sig), ds.dp(1, 3, 2, 5, None, True)[0])
    assert len(u_raw_b) < len(p_raw_b)


def test_websocket_compression_is_negotiated(make_ds):
    ds = make_ds("single")

    async def go(base, client):
        url = base.replace("http://", "ws://") + "/api/v1/datasets/single/ws"
        conn = await tornado.websocket.websocket_connect(url, compression_options={})
        ext = conn.headers.get("Sec-WebSocket-Extensions", "")
        hdr, payload = await ask(conn, dict(op="dp", rid=1, y0=2, x0=3, inpaint=False))
        conn.close()
        return ext, hdr, payload
    ext, hdr, payload = run({"single": ds}, go)
    assert "permessage-deflate" in ext
    assert np.array_equal(_dp_image(hdr, payload, ds.sig_shape), ds.dp(2, 3, 3, 4, None, False)[0])


# --------------------------------------------------------------------------- live previews, keep, drop
def test_preview_is_the_exact_image_on_a_coarse_grid(make_ds):
    """step adapts to the speed (tiny data: down to 1); a preview is never cached or listed as a layer."""
    ds = make_ds("multi")                                                # two poses, DP offsets, inpainting
    ref = ds.virtual(np.stack([detector_weight(d, ds) for d in DETS]))
    for step in (1, 2, 3):
        assert np.array_equal(ds.stack.preview(np.stack([detector_weight(d, ds) for d in DETS]), True, step),
                              ref[:, ::step, ::step])
    before = list(ds.layers)

    class NoCache:
        def __getattr__(self, name):
            pytest.fail("a preview used the disk cache")

    async def go(base, client):
        conn = await ws(base, "multi")
        out = await ask(conn, dict(op="virtual", rid=3, dets=DETS, preview=True))
        conn.close()
        return out
    h, p = run({"multi": ds}, go, cache=NoCache())
    s, (ny, nx) = h["step"], ds.shape
    assert h["op"] == "virtual" and h["rid"] == 3 and h["preview"] is True and h["final"] is True and "layers" not in h
    assert h["shape"] == [ny, nx] and h["names"][0].startswith("virtual: ")
    got = np.frombuffer(p, "<f4").reshape(h["k"], -(-ny // s), -(-nx // s))
    assert np.array_equal(got, ref[:, ::s, ::s]) and list(ds.layers) == before


def test_preview_step_follows_the_speed(make_ds, monkeypatch):
    ds, steps = make_ds("single"), []
    real = ds.stack.preview

    def slow(w, inpaint, step):
        steps.append(step)
        if len(steps) < 4:
            time.sleep(0.06)
        return real(w, inpaint, step)
    monkeypatch.setattr(ds.stack, "preview", slow)
    monkeypatch.setattr(server, "PREVIEW_LINES", 6 / 5)                  # a 6 x 9 scan: up to step 8

    async def go(base, client):
        conn = await ws(base, "single")
        for i in range(7):
            await ask(conn, dict(op="virtual", rid=i, det=DETS[0], preview=True))
        conn.close()
    run({"single": ds}, go)
    assert steps == [1, 2, 4, 8, 4, 2, 1]
    steps.clear()
    monkeypatch.setattr(server, "PREVIEW_LINES", 3)                      # at least three rows stay
    run({"single": ds}, go)
    assert steps == [1, 2, 2, 2, 1, 1, 1]


def test_preview_refused_without_steps(make_ds, monkeypatch):
    ds = make_ds("single")
    monkeypatch.setattr(ds.poses[0], "can_step", False, raising=False)
    assert ds.meta()["preview"] is False

    async def go(base, client):
        conn = await ws(base, "single")
        out = await ask(conn, dict(op="virtual", rid=1, det=DETS[0], preview=True))
        conn.close()
        return out
    h, _ = run({"single": ds}, go)
    assert h["op"] == "error" and h["rid"] == 1 and "no live previews" in h["message"]


def test_keep_and_drop(make_ds):
    """keep=false leaves no layer behind; "keep" makes one from the finished image; "drop" removes only those."""
    ds = make_ds("single")
    before = list(ds.layers)

    async def go(base, client):
        conn = await ws(base, "single")
        early = await ask(conn, dict(op="keep", rid=1))
        fh, fp = (await virtual(conn, dict(op="virtual", rid=2, det=DETS[0], keep=False)))[-1]
        assert list(ds.layers) == before
        stale = await ask(conn, dict(op="keep", rid=30, image=1))
        assert stale[0]["op"] == "error" and stale[0]["rid"] == 30         # not the image the client is looking at
        kept, _ = await ask(conn, dict(op="keep", rid=3, image=2))
        listed = [lay["id"] for lay in json.loads((await client.fetch(base + "/api/v1/datasets/")).body)[0]["layers"]]
        img = (await client.fetch(f"{base}/api/v1/datasets/single/layers/{kept['layers'][0]}")).body
        dropped, _ = await ask(conn, dict(op="drop", rid=4, layer=kept["layers"][0]))
        again = await ask(conn, dict(op="drop", rid=5, layer=kept["layers"][0]))
        own = await ask(conn, dict(op="drop", rid=6, layer=before[0]))
        conn.close()
        return early, fh, fp, kept, listed, img, dropped, again, own
    early, fh, fp, kept, listed, img, dropped, again, own = run({"single": ds}, go)
    assert early[0]["op"] == "error" and "no finished virtual image" in early[0]["message"]
    assert "layers" not in fh and kept["op"] == "kept" and kept["rid"] == 3 and kept["names"] == fh["names"]
    assert listed == before + kept["layers"] and img == fp
    assert dropped == dict(op="dropped", rid=4, layer=kept["layers"][0]) and list(ds.layers) == before
    for h, _ in (again, own):
        assert h["op"] == "error" and "not a kept virtual image" in h["message"]


def test_closing_the_page_stops_its_job(make_ds, monkeypatch):
    """Every visit to a dataset without maps starts an image; a closed tab must not block the next one."""
    ds, seen = make_ds("single"), []

    def virtual(w, inpaint=True, block=16, cancel=None, progress=None, **_):
        t0 = time.perf_counter()
        while not cancel() and time.perf_counter() - t0 < 5:
            time.sleep(0.01)
        seen.append(time.perf_counter() - t0)
        return None
    monkeypatch.setattr(ds, "virtual", virtual)

    async def go(base, client):
        conn = await ws(base, "single")
        await conn.write_message(json.dumps(dict(op="virtual", rid=1, det=DETS[0])))
        await asyncio.sleep(0.1)
        conn.close()
        while not seen:
            await asyncio.sleep(0.02)
    run({"single": ds}, go)
    assert seen[0] < 2


def test_waiting_for_the_mean_pattern_does_not_stop_hovering(make_ds, monkeypatch):
    slow, other = make_ds("single"), make_ds("bare")
    release, real = threading.Event(), other.overview
    monkeypatch.setattr(slow, "overview", lambda: (release.wait(10), real())[1])

    async def go(base, client):
        waiting = [asyncio.ensure_future(client.fetch(f"{base}/api/v1/datasets/single/detector")) for _ in range(6)]
        await asyncio.sleep(0.1)
        conn = await ws(base, "bare")
        h, _ = await ask(conn, dict(op="dp", rid=1, y0=0, x0=1), timeout=3)
        release.set()
        conn.close()
        await asyncio.gather(*waiting)
        return h
    assert run({"single": slow, "bare": other}, go)["op"] == "dp"
