"""M1 server changes: WebSocket origin check, request validation and error replies, virtual-image disk cache,
per-dataset load isolation. Uses the synthetic data and fixtures of conftest.py."""
import asyncio
import copy
import json
import logging
import struct

import numpy as np
import pytest
import tornado.httpclient
import tornado.httpserver
import tornado.testing
import tornado.websocket

from stemview.config import ConfigError
from stemview.core import VirtualCache
from stemview.server import detector_weight, host_allowlist, host_name, load_datasets, make_app, serve, warmup


def unpack(msg):
    (hlen,) = struct.unpack_from("<I", msg, 0)
    return json.loads(msg[4:4 + hlen].decode()), msg[4 + hlen:]


def run(datasets, fn, cache=None, timeout=30, hosts=None):
    async def main():
        sock, port = tornado.testing.bind_unused_port()
        server = tornado.httpserver.HTTPServer(make_app(datasets, cache, hosts))
        server.add_sockets([sock])
        try:
            return await asyncio.wait_for(fn(port), timeout)
        finally:
            server.stop()
            await server.close_all_connections()
    return asyncio.run(main())


async def ws(port, did="single", origin=None):
    req = tornado.httpclient.HTTPRequest(f"ws://127.0.0.1:{port}/api/v1/datasets/{did}/ws",
                                         headers={"Origin": origin} if origin else {})
    return await tornado.websocket.websocket_connect(req)


async def recv(conn, timeout=10):
    msg = await asyncio.wait_for(conn.read_message(), timeout)
    assert msg is not None, "connection closed"
    return unpack(msg)


# --------------------------------------------------------------------------- origin
@pytest.mark.parametrize("origin,ok", [
    (None, True),                                   # scripts / native clients send no Origin
    ("http://127.0.0.1:{port}", True),              # the page served by this server
    ("HTTP://127.0.0.1:{port}", True),
    ("tauri://localhost", True),                    # the desktop shell (macOS / Linux) ...
    ("http://tauri.localhost", True),               # ... and Windows
    ("http://evil.example", False),                 # any other web page in the user's browser
    ("http://127.0.0.1:1", False),                  # another local server
    ("null", False),
])
def test_ws_origin(make_ds, origin, ok):
    async def go(port):
        try:
            conn = await ws(port, origin=origin and origin.format(port=port))
        except tornado.httpclient.HTTPClientError as e:
            return e.code
        await conn.write_message(json.dumps(dict(op="dp", rid=1, y0=0, x0=0)))
        hdr, _ = await recv(conn)
        conn.close()
        return hdr["op"]
    assert run({"single": make_ds("single")}, go) == ("dp" if ok else 403)


# --------------------------------------------------------------------------- request validation
@pytest.mark.parametrize("msg,rid,text", [
    ("not json", None, "JSONDecodeError"),
    ("[1, 2]", None, "a request must be a JSON object"),
    ('{"rid": 4}', 4, "KeyError: 'op'"),
    ('{"op": "virtual", "rid": 5, "det": {"kind": "ring", "r0": 3}}', 5, "ring detector needs 'r1'"),
    ('{"op": "virtual", "rid": 6, "det": {"kind": "disk", "r1": "big"}}', 6, "'r1' must be a number"),
    ('{"op": "virtual", "rid": 7, "det": {"kind": "spots", "points": [[1, 2, 3]], "r": 2}}', 7, "list of [y, x]"),
    ('{"op": "virtual", "rid": 8}', 8, "KeyError: 'det'"),
])
def test_ws_error_replies(make_ds, msg, rid, text):
    async def go(port):
        conn = await ws(port)
        await conn.write_message(msg)
        err = await recv(conn, 5)
        await conn.write_message(json.dumps(dict(op="dp", rid=99, y0=0, x0=0)))     # socket still usable
        ok = await recv(conn, 5)
        conn.close()
        return err, ok
    (eh, ep), (oh, _) = run({"single": make_ds("single")}, go)
    assert eh["op"] == "error" and eh["rid"] == rid and text in eh["message"] and ep == b""
    assert oh["op"] == "dp" and oh["rid"] == 99


# --------------------------------------------------------------------------- disk cache
def _virtual(port, did, det, inpaint=True):
    async def go():
        conn = await ws(port, did)
        await conn.write_message(json.dumps(dict(op="virtual", rid=1, det=det, inpaint=inpaint)))
        msgs = []
        while not (msgs and msgs[-1][0]["final"]):
            msgs.append(await recv(conn, 30))
        conn.close()
        return msgs
    return go()


def test_virtual_disk_cache(synth, make_ds, tmp_path):
    cache = VirtualCache(tmp_path / "cache")
    det = {"kind": "ring", "r0": 20, "r1": 60}
    first = run({"multi": make_ds("multi")}, lambda port: _virtual(port, "multi", det), cache)
    assert len(first) == 2 and not first[0][0]["final"]                    # progress + final: computed
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 1
    ds = make_ds("multi")                                                  # a "restarted" server
    again = run({"multi": ds}, lambda port: _virtual(port, "multi", det), cache)
    assert len(again) == 1 and again[0][0]["final"]                        # one final frame, from the cache
    fh, fp = again[0]
    assert set(fh) == set(first[-1][0]) and fh["names"] == first[-1][0]["names"]
    assert fh["ranges"] == first[-1][0]["ranges"]
    assert fp == first[-1][1] and fh["layers"][0] in ds.layers
    assert np.array_equal(np.frombuffer(fp, "<f4").reshape(ds.shape), ds.virtual(detector_weight(det, ds)))
    other = run({"multi": make_ds("multi")}, lambda port: _virtual(port, "multi", det, inpaint=False), cache)
    assert len(other) == 2                                                 # inpaint off: a different entry
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 2


def test_virtual_key(synth, make_ds, tmp_path):
    ds, w = make_ds("multi"), np.ones((512, 512), np.float32)
    k = ds.virtual_key(w)
    assert k == make_ds("multi").virtual_key(w) and len(k) == 64
    assert k != ds.virtual_key(w, inpaint=False) and k != ds.virtual_key(w * 2)
    assert k != make_ds(synth.specs["multi"].variant(dp_offsets=[[0, 0], [0, 0]])).virtual_key(w)
    assert k != make_ds(synth.specs["multi"].variant("other")).virtual_key(w)         # dataset id


# --------------------------------------------------------------------------- loading
def test_load_datasets_skips_bad_ones(synth, caplog):
    good = copy.deepcopy(synth.specs["single"].cfg)
    bad_file = dict(good, id="bad_file", prep=str(synth.root / "missing.npz"))
    bad_pose = dict(good, id="bad_pose", poses=[str(synth.root / "nope.toml")])
    dup = dict(copy.deepcopy(synth.specs["bare"].cfg), id="single")
    with caplog.at_level(logging.ERROR, "stemview"):
        ds = load_datasets([bad_file, good, bad_pose, dup])
    assert list(ds) == ["single"] and ds["single"].n_poses == 1
    msgs = [r.getMessage() for r in caplog.records]
    assert any("bad_file" in m and "correction.mask" in m and "file not found" in m for m in msgs)
    assert any("bad_pose" in m and "source.poses[0]" in m for m in msgs)
    assert any("duplicate dataset id 'single'" in m for m in msgs)
    with pytest.raises(ConfigError, match="no dataset could be loaded"):
        serve([bad_file], "127.0.0.1", 0)


def test_virtual_key_tracks_data_files(synth, make_ds, tmp_path):
    import os
    import shutil
    d = tmp_path / "copy"
    shutil.copytree(synth.root, d, ignore=shutil.ignore_patterns("v1cfg", "converted"))
    cfg = dict(copy.deepcopy(synth.specs["bare"].cfg), poses=[str(d / "pose0_short.toml")], prep=str(d / "prep.npz"))
    w = np.ones((512, 512), np.float32)
    k = make_ds(synth.specs["bare"].variant(**cfg)).virtual_key(w)
    st = os.stat(d / "pose0_values.bin")
    os.utime(d / "pose0_values.bin", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))      # data file rewritten
    assert make_ds(synth.specs["bare"].variant(**cfg)).virtual_key(w) != k


def test_warmup_drops_datasets_whose_kernels_fail(make_ds, caplog):
    good, bad = make_ds("single"), make_ds("bare")

    def boom():
        raise RuntimeError("no kernel for this dtype")
    bad.poses[0].warmup = boom
    with caplog.at_level(logging.ERROR, "stemview"):
        left = warmup({"single": good, "bare": bad})
    assert list(left) == ["single"]
    assert "skipped: dataset 'bare': its reader kernels failed: RuntimeError: no kernel" in caplog.text


def test_virtual_with_broken_cache(synth, make_ds, caplog):
    """A cache that raises (or returns garbage) never fails the request: the image is computed."""
    class Broken:
        def __init__(self, mode):
            self.mode = mode

        def get(self, key):
            if self.mode == "raise":
                raise OSError("disk on fire")
            return np.zeros((2, 2), np.float32)                             # wrong shape: ignored

        def put(self, key, arr):
            raise OSError("read-only file system")
    det = {"kind": "ring", "r0": 20, "r1": 60}
    ds = make_ds("multi")
    ref = ds.virtual(detector_weight(det, ds))
    for mode in ("raise", "garbage"):
        with caplog.at_level(logging.WARNING, "stemview"):
            msgs = run({"multi": make_ds("multi")}, lambda port: _virtual(port, "multi", det), Broken(mode))
        fh, fp = msgs[-1]
        assert fh["op"] == "virtual" and fh["final"] and np.array_equal(np.frombuffer(fp, "<f4").reshape(6, 9), ref)
    assert "virtual cache lookup failed" in caplog.text and "virtual cache store failed" in caplog.text
    assert "ignoring a cached image of shape (2, 2)" in caplog.text


# --------------------------------------------------------------------------- Host allow-list (DNS rebinding)
PATHS = ["/api/v1/info", "/api/v1/datasets/", "/api/v1/datasets/single/layers/total",
         "/api/v1/datasets/single/detector", "/api/v1/datasets/single/overlay"]


@pytest.mark.parametrize("host,code", [("127.0.0.1:{port}", 200), ("localhost:{port}", 200), ("[::1]:{port}", 200),
                                       ("LOCALHOST", 200), ("evil.example:{port}", 403), ("ws1:{port}", 403),
                                       ("", 403)])
def test_host_header_checked_on_every_route(make_ds, host, code):
    async def go(port):
        client = tornado.httpclient.AsyncHTTPClient(force_instance=True)
        try:
            rs = [await client.fetch(f"http://127.0.0.1:{port}{p}", headers={"Host": host.format(port=port)},
                                     raise_error=False) for p in PATHS]
        finally:
            client.close()
        try:                                          # DNS rebinding: Origin and Host agree, both foreign
            h = host.format(port=port)
            req = tornado.httpclient.HTTPRequest(f"ws://127.0.0.1:{port}/api/v1/datasets/single/ws",
                                                 headers={"Host": h, "Origin": f"http://{h}"})
            conn = await tornado.websocket.websocket_connect(req)
            conn.close()
            ws_code = 101
        except tornado.httpclient.HTTPClientError as e:
            ws_code = e.code
        return [r.code for r in rs], ws_code
    codes, ws_code = run({"single": make_ds("single")}, go)
    assert codes == [code] * len(PATHS)
    assert ws_code == (101 if code == 200 else 403)


@pytest.mark.parametrize("host,allowed", [("127.0.0.1:{port}", True), ("evil.example:{port}", False), ("", False)])
def test_host_header_checked_on_client_routes(make_ds, host, allowed):
    """/ and /assets/ (the web client) are behind the same Host check, whether or not the client is built."""
    async def go(port):
        client = tornado.httpclient.AsyncHTTPClient(force_instance=True)
        try:
            return [(await client.fetch(f"http://127.0.0.1:{port}{p}", headers={"Host": host.format(port=port)},
                                        raise_error=False)).code for p in ("/", "/assets/index.js", "/assets/../x")]
        finally:
            client.close()
    codes = run({"single": make_ds("single")}, go)
    if allowed:                                     # index (built or 503), unknown asset, traversal refused
        assert codes[0] in (200, 503) and codes[1] == 404 and codes[2] in (403, 404)
    else:
        assert codes == [403, 403, 403]


def test_host_allowlist():
    assert host_allowlist() == {"localhost", "127.0.0.1", "::1"}
    assert host_allowlist("0.0.0.0") == host_allowlist("::") == host_allowlist()
    assert host_allowlist("10.0.0.5", ["WS1", "ws1.lab:9123"]) == host_allowlist() | {"10.0.0.5", "ws1", "ws1.lab"}
    assert "::1" in host_allowlist("::1") and host_name("[::1]:9123") == "::1" and host_name("A:1") == "a"

    async def go(port):
        client = tornado.httpclient.AsyncHTTPClient(force_instance=True)
        try:
            r = await client.fetch(f"http://127.0.0.1:{port}/api/v1/datasets/", headers={"Host": "ws1:9123"})
        finally:
            client.close()
        return r.code
    assert run({}, go, hosts=host_allowlist("0.0.0.0", ["ws1"])) == 200
