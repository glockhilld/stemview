"""WebSocket protocol: dp and virtual round trips, decoded and compared with the dense-volume references.

Frame format (server -> client): u32 LE header length (incl. pad) | JSON header | space pad to 4 | payload.
"""
import asyncio
import json
import struct

import numpy as np
import pytest
import tornado.websocket

from stemview.server import describe, finite_range, jsonable

SIG = 512                                   # synthetic detector size (conftest); stemview.data has no SIG since M1
NPIX = SIG * SIG


def unpack(msg):
    assert isinstance(msg, bytes)
    (hlen,) = struct.unpack_from("<I", msg, 0)
    assert (4 + hlen) % 4 == 0
    return json.loads(msg[4:4 + hlen].decode()), msg[4 + hlen:]


def decode_dp(hdr, payload):
    if hdr["enc"] == "sparse":
        nnz = hdr["nnz"]
        assert len(payload) == 8 * nnz
        idx = np.frombuffer(payload[:4 * nnz], "<u4")
        img = np.zeros(NPIX, np.float32)
        img[idx] = np.frombuffer(payload[4 * nnz:], "<f4")
        assert len(np.unique(idx)) == nnz and np.all(np.diff(idx.astype(np.int64)) > 0)
        return img.reshape(SIG, SIG)
    assert hdr["enc"] == "dense" and "nnz" not in hdr and len(payload) == 4 * NPIX
    return np.frombuffer(payload, "<f4").reshape(SIG, SIG)


async def connect(base, did):
    return await tornado.websocket.websocket_connect(base.replace("http://", "ws://") + f"/api/v1/datasets/{did}/ws")


async def recv(conn, timeout=10.0):
    msg = await asyncio.wait_for(conn.read_message(), timeout)
    assert msg is not None, "connection closed"
    return unpack(msg)


async def ask(conn, req, timeout=10.0):
    await conn.write_message(json.dumps(req))
    return await recv(conn, timeout)


def ws_session(run_server, datasets, did, body):
    """Run `await body(conn, base, client)` on a WebSocket to dataset `did`."""
    async def go(base, client):
        conn = await connect(base, did)
        try:
            return await body(conn, base, client)
        finally:
            conn.close()
    return run_server(datasets, go)


# --------------------------------------------------------------------------- dp
DP_CASES = [
    # name, request fields, expected enc
    ("multi", dict(y0=1, y1=2, x0=3, x1=4, poses=None, inpaint=True), "sparse"),     # single pixel, 2 poses
    ("multi", dict(y0=2, y1=3, x0=3, x1=4, poses=None, inpaint=True), "dense"),      # holds the dense frame
    ("multi", dict(y0=0, y1=6, x0=0, x1=9, poses=[1], inpaint=False), "sparse"),     # rect, pose subset
    ("multi", dict(y0=0, y1=6, x0=0, x1=9, poses=None, inpaint=True), "dense"),
    ("multi", dict(y0=5, y1=6, x0=0, x1=1, poses=None, inpaint=True), "sparse"),     # no frames at all
    ("single", dict(y0=3, y1=4, x0=4, x1=5, poses=[0], inpaint=False), "dense"),
    ("single", dict(y0=0, y1=2, x0=0, x1=3, poses=None, inpaint=True), "sparse"),
    ("bare", dict(y0=4, y1=5, x0=7, x1=8, poses=None, inpaint=True), "sparse"),
]


@pytest.mark.parametrize("name,fields,enc", DP_CASES)
def test_ws_dp(run_server, synth, make_ds, name, fields, enc):
    spec = synth.specs[name]
    ds = make_ds(spec)
    req = dict(op="dp", rid=17, **fields)
    hdr, payload = ws_session(run_server, {name: ds}, name, lambda conn, *_: ask(conn, req))
    rect = (fields["y0"], fields["y1"], fields["x0"], fields["x1"])
    ref, n = synth.ref_dp(spec, *rect, poses=fields["poses"], inpaint=fields["inpaint"])
    ref = ref.astype(np.float32)
    img = decode_dp(hdr, payload)
    assert np.array_equal(img, ref)
    single = (rect[1] - rect[0]) * (rect[3] - rect[2]) == 1
    keys = {"op", "rid", "y0", "y1", "x0", "x1", "n", "total", "max", "result", "ms", "enc", "dtype"}
    assert set(hdr) == keys | ({"nnz"} if enc == "sparse" else set())
    assert hdr["op"] == "dp" and hdr["rid"] == 17 and hdr["enc"] == enc
    assert [hdr["y0"], hdr["y1"], hdr["x0"], hdr["x1"]] == list(rect)
    assert hdr["n"] == n
    assert hdr["total"] == float(ref.sum()) and hdr["max"] == float(ref.max())
    if enc == "sparse":
        assert hdr["nnz"] == np.count_nonzero(ref)
    assert isinstance(hdr["ms"], (int, float)) and hdr["ms"] >= 0
    # merged plugin results: point() for one pixel, region() for a rectangle (None without plugins)
    want = ds.point(rect[0], rect[2]) if single else ds.region(*rect)
    assert hdr["result"] == jsonable(want)


@pytest.mark.parametrize("nnz,enc", [(NPIX // 2 - 1, "sparse"), (NPIX // 2, "dense")])
def test_ws_dp_encoding_threshold(run_server, make_ds, nnz, enc):
    """sparse (u32 indices + f32 values) iff nnz < NPIX // 2, else dense f32."""
    ds = make_ds("bare")
    rng = np.random.default_rng(nnz)
    img = np.zeros(NPIX, np.float32)
    img[rng.choice(NPIX, nnz, replace=False)] = rng.uniform(-2, 5, nnz).astype(np.float32) + 10
    img = img.reshape(SIG, SIG)
    ds.dp = lambda *a, **k: (img, 3)                    # instance override: exercise the encoder only
    req = dict(op="dp", rid=6, y0=1, y1=2, x0=1, x1=2)
    hdr, payload = ws_session(run_server, {"bare": ds}, "bare", lambda conn, *_: ask(conn, req))
    assert hdr["enc"] == enc and hdr["n"] == 3
    assert np.array_equal(decode_dp(hdr, payload), img)
    assert hdr["total"] == float(img.ravel().sum()) and hdr["max"] == float(img.max())


def test_ws_dp_spot_strain_result(run_server, synth, make_ds):
    """End to end with the real spot_strain plugin: the dp reply carries ds.point() for a pixel, ds.region() for a
    rectangle, JSON-identical to calling the Dataset directly."""
    ds = make_ds("multi")
    reqs = [dict(op="dp", rid=1, y0=1, x0=3), dict(op="dp", rid=2, y0=1, y1=4, x0=2, x1=7)]

    async def body(conn, *_):
        return [await ask(conn, r) for r in reqs]
    (ph, _), (rh, _) = ws_session(run_server, {"multi": ds}, "multi", body)
    assert ph["result"] == json.loads(json.dumps(ds.point(1, 3), allow_nan=False))
    assert rh["result"] == json.loads(json.dumps(ds.region(1, 4, 2, 7), allow_nan=False))
    kv = {r["label"]: r for r in ph["result"]["tables"][0]["rows"]}
    assert kv["εxx"]["value"] == pytest.approx(synth.strain["exx"][1, 3] * 100, rel=1e-12)
    assert [t["title"] for t in rh["result"]["tables"]] == ["strain in ROI"]


def test_ws_dp_spot_strain_nan_descan(run_server, synth, make_ds):
    """A NaN descan (and so NaN expected / predicted positions) must not break the reply (pack: allow_nan=False)."""
    st = dict(synth.strain)
    st["ty"] = np.full_like(st["exx"], np.nan)
    p = synth.root / "strain_ws_nandescan_m2.npz"
    np.savez(p, **st)
    ds = make_ds(synth.specs["multi"].variant(strain=str(p)))
    hdr, _ = ws_session(run_server, {"multi": ds}, "multi",
                        lambda conn, *_: ask(conn, dict(op="dp", rid=1, y0=1, x0=3)))
    res = hdr["result"]
    assert not any(q["group"] in ("reference + model", "displacement") for q in res["prims"])
    assert all(r["label"] != "descan" for r in res["tables"][0]["rows"])


@pytest.mark.parametrize("fields,clipped", [
    (dict(y0=-3, x0=100), (0, 1, 8, 9)),                     # y1/x1 default to y0+1/x0+1 after clipping
    (dict(y0=2, y1=1, x0=1, x1=100), (2, 3, 1, 9)),          # y1 <= y0 -> y0+1; x1 clipped to nx
    (dict(y0=2.7, y1=4.2, x0=0, x1=2), (2, 4, 0, 2)),        # floats truncated
    (dict(y0=99, y1=200, x0=-5, x1=-1), (5, 6, 0, 1)),
])
def test_ws_dp_clipping(run_server, synth, make_ds, fields, clipped):
    spec = synth.specs["multi"]
    req = dict(op="dp", rid=2, **fields)                      # no poses/inpaint: defaults None/True
    hdr, payload = ws_session(run_server, {"multi": make_ds(spec)}, "multi", lambda conn, *_: ask(conn, req))
    assert (hdr["y0"], hdr["y1"], hdr["x0"], hdr["x1"]) == clipped
    ref, n = synth.ref_dp(spec, *clipped, inpaint=True)
    assert hdr["n"] == n and np.array_equal(decode_dp(hdr, payload), ref.astype(np.float32))


def test_ws_dp_error_reply_and_unknown_op(run_server, make_ds):
    async def body(conn, *_):
        err = await ask(conn, {"op": "dp", "rid": 3})                         # missing y0
        await conn.write_message(json.dumps({"op": "nope", "rid": 4}))       # ignored, no reply
        await conn.write_message(json.dumps({"op": "cancel"}))               # no reply either
        ok = await ask(conn, dict(op="dp", rid=5, y0=0, x0=0))
        return err, ok
    (eh, ep), (oh, _) = ws_session(run_server, {"single": make_ds("single")}, "single", body)
    assert eh == {"op": "error", "rid": 3, "message": "KeyError: 'y0'"} and ep == b""
    assert oh["op"] == "dp" and oh["rid"] == 5                              # the socket stays usable


def test_ws_unknown_dataset_closes(run_server, make_ds):
    async def go(base, client):
        conn = await connect(base, "nope")
        msg = await asyncio.wait_for(conn.read_message(), 5)
        return msg, conn.close_code, conn.close_reason
    msg, code, reason = run_server({"single": make_ds("single")}, go)
    assert msg is None and code == 4004 and reason == "unknown dataset"


def test_ws_invalid_json_gets_error_reply(run_server, make_ds):
    # M1 fix (was a strict xfail): a non-JSON message raised UnboundLocalError in on_message's except block
    # (req unbound); tornado then closed the socket instead of replying with an error
    async def body(conn, *_):
        await conn.write_message("this is not json")
        return await recv(conn, timeout=1.0)
    hdr, _ = ws_session(run_server, {"single": make_ds("single")}, "single", body)
    assert hdr["op"] == "error" and hdr["rid"] is None


# --------------------------------------------------------------------------- virtual
VIRT_CASES = [
    ("multi", {"kind": "ring", "cy": 250.0, "cx": 228.4, "r0": 20, "r1": 30.5}, True,
     "virtual: ring 20-30 px (10-15 mrad)"),
    ("multi", {"kind": "spots", "points": [[200, 230], [290.5, 220.25]], "r": 6.5}, False,
     "virtual: 2 disks r 6"),
    ("single", {"kind": "rect", "y0": 230, "y1": 245, "x0": 240, "x1": 252}, True,
     "virtual: rect y230-245 x240-252"),
    ("single", {"kind": "disk", "cy": 240.5, "cx": 250.0, "r1": 12.25}, False,
     "virtual: disk r 12 px @(240,250)"),
]


def _ref_weight(det):
    yy, xx = np.mgrid[:SIG, :SIG].astype(np.float64)
    k = det["kind"]
    if k in ("ring", "disk"):
        d2 = (yy - det["cy"]) ** 2 + (xx - det["cx"]) ** 2
        r0 = det.get("r0", 0) if k == "ring" else 0
        return ((d2 >= r0 ** 2) & (d2 < det["r1"] ** 2)).astype(np.float32)
    if k == "rect":
        return ((yy >= det["y0"]) & (yy < det["y1"]) & (xx >= det["x0"]) & (xx < det["x1"])).astype(np.float32)
    w = np.zeros((SIG, SIG), bool)
    for cy, cx in det["points"]:
        w |= (yy - cy) ** 2 + (xx - cx) ** 2 < det["r"] ** 2
    return w.astype(np.float32)


@pytest.mark.parametrize("name,det,inpaint,label", VIRT_CASES)
def test_ws_virtual(run_server, synth, make_ds, name, det, inpaint, label):
    spec = synth.specs[name]
    ds = make_ds(spec)
    ny, nx = spec.shape

    async def body(conn, base, client):
        await conn.write_message(json.dumps(dict(op="virtual", rid=42, det=det, inpaint=inpaint)))
        msgs = []
        while True:
            hdr, payload = await recv(conn, 30)
            msgs.append((hdr, payload))
            if hdr.get("final"):
                break
        (lid,) = msgs[-1][0]["layers"]
        layer = await client.fetch(f"{base}/api/v1/datasets/{name}/layers/{lid}")
        listing = await client.fetch(f"{base}/api/v1/datasets/")
        return msgs, layer, json.loads(listing.body)

    msgs, layer, listing = ws_session(run_server, {name: ds}, name, body)
    ref = synth.ref_virtual(spec, _ref_weight(det), inpaint, "code").astype(np.float32)

    *progress, (fh, fp) = msgs
    assert len(progress) == 1                         # one block (ny < 16): one progress frame, then final
    for ph, pp in progress:
        assert set(ph) == {"op", "rid", "k", "done", "total", "final", "shape", "ranges", "names"}
        assert ph["op"] == "virtual" and ph["rid"] == 42 and ph["final"] is False and ph["k"] == 1
        assert ph["done"] == ny and ph["total"] == ny and ph["shape"] == [ny, nx]
        snap = np.frombuffer(pp, "<f4").reshape(ny, nx)
        assert np.array_equal(snap[:ph["done"]], ref[:ph["done"]])
        assert ph["ranges"] == [finite_range(snap[:ph["done"]])]

    assert set(fh) == {"op", "rid", "k", "done", "total", "final", "shape", "ranges", "layers", "names", "seconds"}
    assert fh["op"] == "virtual" and fh["rid"] == 42 and fh["final"] is True and fh["k"] == 1
    assert fh["done"] == ny and fh["total"] == ny and fh["shape"] == [ny, nx]
    img = np.frombuffer(fp, "<f4").reshape(ny, nx)
    assert np.array_equal(img, ref)
    assert fh["ranges"] == [finite_range(ref)]
    (lid,) = fh["layers"]
    assert fh["names"] == [label] and lid.startswith("virtual_") and lid[8:].replace("_", "").isdigit()
    assert isinstance(fh["seconds"], (int, float))
    assert describe(det, ds) == label[len("virtual: "):]

    # the result is registered as a layer on the dataset and served like any other
    assert lid in ds.layers and np.array_equal(ds.layers[lid].array(), ref)
    assert np.array_equal(np.frombuffer(layer.body, "<f4").reshape(ny, nx), ref)
    assert json.loads(layer.headers["X-Shape"]) == [ny, nx]
    assert listing[0]["layers"][-1] == dict(id=lid, name=label, group="virtual", cmap="gray", symmetric=False,
                                            unit="")


def test_ws_virtual_progress_throttle(run_server, synth, make_ds):
    """40-row grid (rows >= 6 lie outside the pose scan) -> blocks of 16 rows: done = 16, (32), 40.

    The first block is always sent, intermediate ones only if >= 0.7 s passed, the last one always."""
    spec = synth.specs["single"].variant("tall", grid=[0, 40, 0, 9])
    ds = make_ds(spec)
    det = {"kind": "disk", "cy": 240.5, "cx": 250.0, "r1": 12.25}

    async def body(conn, *_):
        await conn.write_message(json.dumps(dict(op="virtual", rid=3, det=det, inpaint=True)))
        msgs = []
        while not (msgs and msgs[-1][0]["final"]):
            msgs.append(await recv(conn, 30))
        return msgs

    msgs = ws_session(run_server, {"tall": ds}, "tall", body)
    ref = synth.ref_virtual(spec, _ref_weight(det), True, "code").astype(np.float32)
    assert ref.shape == (40, 9) and ref[:6].any() and not ref[6:].any()
    *progress, (fh, fp) = msgs
    done = [h["done"] for h, _ in progress]
    assert done[0] == 16 and done[-1] == 40 and set(done) <= {16, 32, 40} and done == sorted(done)
    for h, p in progress:
        snap = np.frombuffer(p, "<f4").reshape(40, 9)
        assert h["final"] is False and h["total"] == 40 and h["shape"] == [40, 9] and h["k"] == 1
        assert np.array_equal(snap[:h["done"]], ref[:h["done"]]) and not snap[h["done"]:].any()
        assert h["ranges"] == [finite_range(snap[:h["done"]])]
    assert fh["final"] is True and fh["done"] == 40
    assert np.array_equal(np.frombuffer(fp, "<f4").reshape(40, 9), ref)


def test_ws_virtual_latest_request_wins(run_server, synth, make_ds):
    spec = synth.specs["multi"]
    det_a = {"kind": "ring", "cy": 250.0, "cx": 228.4, "r0": 0, "r1": 100}
    det_b = {"kind": "rect", "y0": 220, "y1": 250, "x0": 230, "x1": 260}

    async def body(conn, *_):
        await conn.write_message(json.dumps(dict(op="virtual", rid=1, det=det_a)))
        await conn.write_message(json.dumps(dict(op="virtual", rid=2, det=det_b)))
        msgs = []
        while True:
            hdr, payload = await recv(conn, 30)
            msgs.append((hdr, payload))
            if hdr.get("final") and hdr["rid"] == 2:
                return msgs

    msgs = ws_session(run_server, {"multi": make_ds(spec)}, "multi", body)
    # rid 1 may or may not have been cancelled in time; either way rid 2 ends the exchange with its final frame
    assert {h["rid"] for h, _ in msgs} <= {1, 2}
    assert sum(1 for h, _ in msgs if h["rid"] == 1 and h["final"]) <= 1
    assert sum(1 for h, _ in msgs if h["rid"] == 2 and h["final"]) == 1
    img = np.frombuffer(msgs[-1][1], "<f4").reshape(spec.shape)
    assert np.array_equal(img, synth.ref_virtual(spec, _ref_weight(det_b), True, "code").astype(np.float32))


def test_ws_virtual_error_reported(run_server, make_ds):
    # M1 fix (was a strict xfail): handle_virtual runs via ensure_future outside on_message's try, so errors
    # (here: unknown detector kind) never reached the client
    async def body(conn, *_):
        await conn.write_message(json.dumps(dict(op="virtual", rid=9, det={"kind": "bogus"})))
        return await recv(conn, timeout=1.0)
    hdr, _ = ws_session(run_server, {"single": make_ds("single")}, "single", body)
    assert hdr["op"] == "error" and hdr["rid"] == 9
