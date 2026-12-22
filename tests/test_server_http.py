"""Server helpers (pack, finite_range, detector_weight, describe) and the REST endpoints."""
import json
import math
import struct

import numpy as np
import pytest

from stemview.data import Layer
from stemview import server
from stemview.server import describe, detector_weight, finite_range, pack, warmup

SIG = 512                                   # synthetic detector size (conftest); stemview.data has no SIG since M1
NPIX = SIG * SIG


# --------------------------------------------------------------------------- pack / finite_range
def _unpack(msg):
    (hlen,) = struct.unpack_from("<I", msg, 0)
    assert (4 + hlen) % 4 == 0
    return json.loads(msg[4:4 + hlen].decode()), msg[4 + hlen:]


def test_pack_exact_bytes():
    assert pack({"a": 1}) == struct.pack("<I", 8) + b'{"a": 1}'                 # 4 + 8: no padding
    assert pack({"ab": 1}, b"xyz") == struct.pack("<I", 12) + b'{"ab": 1}   ' + b"xyz"   # padded with spaces
    for h in ({}, {"op": "dp"}, {"x": "y" * 5}, {"x": "y" * 6}, {"x": "y" * 7}):
        msg = pack(h, b"\x01\x02")
        hdr, payload = _unpack(msg)
        assert hdr == h and payload == b"\x01\x02"


def test_pack_numpy_scalars_become_floats():
    hdr, _ = _unpack(pack({"n": np.int64(3), "v": np.float32(0.5), "i": 2}))
    assert hdr == {"n": 3.0, "v": 0.5, "i": 2}
    assert isinstance(hdr["n"], float) and isinstance(hdr["i"], int)


def test_pack_rejects_nan():
    with pytest.raises(ValueError):
        pack({"v": float("nan")})


def _percentile(v, p):
    v = np.sort(v)
    pos = p / 100 * (len(v) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(v) - 1)
    return float(v[lo] + (pos - lo) * (v[hi] - v[lo]))


def test_finite_range():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 9)).astype(np.float32)
    a[1, 1] = np.nan
    a[2, 2] = np.inf
    a[3, 3] = -np.inf
    v = a[np.isfinite(a)].astype(np.float64)
    r = finite_range(a)
    assert isinstance(r, list) and all(isinstance(x, float) for x in r)
    assert r == pytest.approx([_percentile(v, 0.5), _percentile(v, 99.5)], rel=1e-6)
    assert finite_range(np.full((3, 3), np.nan, np.float32)) == [0.0, 1.0]
    assert finite_range(np.zeros((0, 9), np.float32)) == [0.0, 1.0]
    assert finite_range(np.full((2, 2), 7.0)) == [7.0, 7.0]


# --------------------------------------------------------------------------- detector weights
@pytest.fixture
def ds_single(make_ds):
    return make_ds("single")


def _grid():
    yy, xx = np.mgrid[:SIG, :SIG]
    return yy.astype(np.float64), xx.astype(np.float64)


def test_detector_ring_default_centre(ds_single):
    yy, xx = _grid()
    w = detector_weight({"kind": "ring", "r0": 20, "r1": 30.5}, ds_single)
    d2 = (yy - 250.0) ** 2 + (xx - 228.4) ** 2
    assert w.dtype == np.float32 and w.shape == (SIG, SIG)
    assert np.array_equal(w, ((d2 >= 400) & (d2 < 30.5 ** 2)).astype(np.float32))


def test_detector_ring_explicit_centre_and_no_r0(ds_single):
    yy, xx = _grid()
    w = detector_weight({"kind": "ring", "cy": 240, "cx": 250, "r1": 10.5}, ds_single)
    d2 = (yy - 240) ** 2 + (xx - 250) ** 2
    assert np.array_equal(w, (d2 < 10.5 ** 2).astype(np.float32))


def test_detector_disk_ignores_r0(ds_single):
    yy, xx = _grid()
    w = detector_weight({"kind": "disk", "cy": 240.5, "cx": 250.0, "r0": 5, "r1": 12.25}, ds_single)
    d2 = (yy - 240.5) ** 2 + (xx - 250.0) ** 2
    assert np.array_equal(w, (d2 < 12.25 ** 2).astype(np.float32))


def test_detector_rect(ds_single):
    yy, xx = _grid()
    w = detector_weight({"kind": "rect", "y0": -3, "y1": 250.7, "x0": 200, "x1": 260}, ds_single)
    ref = (yy >= 0) & (yy < 250) & (xx >= 200) & (xx < 260)
    assert w.dtype == np.float32 and np.array_equal(w, ref.astype(np.float32))


def test_detector_spots(ds_single):
    yy, xx = _grid()
    pts = [[200, 230], [290.5, 220.25], [203, 232]]
    w = detector_weight({"kind": "spots", "points": pts, "r": 6.5}, ds_single)
    ref = np.zeros((SIG, SIG), bool)
    for cy, cx in pts:
        ref |= (yy - cy) ** 2 + (xx - cx) ** 2 < 6.5 ** 2
    assert w.dtype == np.float32 and np.array_equal(w, ref.astype(np.float32))


def test_detector_unknown_kind(ds_single):
    with pytest.raises(ValueError):
        detector_weight({"kind": "bogus"}, ds_single)


def test_describe(make_ds):
    single, bare = make_ds("single"), make_ds("bare")
    ring = {"kind": "ring", "cy": 250.0, "cx": 228.4, "r0": 20, "r1": 30.5}
    assert describe(ring, single) == "ring 20-30 px (9-13 mrad)"
    assert describe(ring, bare) == "ring 20-30 px"
    assert describe({"kind": "disk", "cy": 240.5, "cx": 250.0, "r1": 12.25}, single) == "disk r 12 px @(240,250)"
    assert describe({"kind": "rect", "y0": -3, "y1": 250.7, "x0": 200, "x1": 260}, single) == \
        "rect y-3-251 x200-260"
    assert describe({"kind": "spots", "points": [[1, 2], [3, 4]], "r": 6.5}, single) == "2 disks r 6"


@pytest.mark.parametrize("det,label", [({"kind": "ring", "r1": 30}, "ring 0-30 px (0-13 mrad)"),
                                       ({"kind": "disk", "r1": 12}, "disk r 12 px @(250,228)")])
def test_describe_with_defaulted_keys(make_ds, det, label):
    # M1 fix (was a strict xfail): describe() required r0 (ring) / cy, cx (disk) although detector_weight
    # defaults them, so the finished image was lost with a KeyError
    assert describe(det, make_ds("single")) == label


# --------------------------------------------------------------------------- REST endpoints
def _fetch_all(run_server, datasets, paths):
    async def go(base, client):
        return [await client.fetch(base + p, raise_error=False) for p in paths]
    return run_server(datasets, go)


def test_index_and_assets(run_server, make_ds, tmp_path, monkeypatch):
    """The built client: index.html at / (revalidated), content-hashed assets cached for good, no old routes."""
    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><script src=/assets/index-abc.js></script>")
    (web / "assets" / "index-abc.js").write_text("console.log(1)")
    monkeypatch.setattr(server, "WEB", web)
    r_index, r_js, r_missing, r_old, r_alias = _fetch_all(
        run_server, {"single": make_ds("single")},
        ["/", "/assets/index-abc.js", "/assets/nope.js", "/static/app.js", "/api/datasets/"])
    assert r_index.code == 200 and r_index.body == (web / "index.html").read_bytes()
    assert r_index.headers["Cache-Control"] == "no-cache"
    assert r_js.code == 200 and r_js.body == b"console.log(1)"
    assert r_js.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    assert r_missing.code == r_old.code == r_alias.code == 404       # M2 client and M1 aliases are gone (M3)


def test_index_when_the_client_is_not_built(run_server, make_ds, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WEB", tmp_path / "missing")
    (r,) = _fetch_all(run_server, {"single": make_ds("single")}, ["/"])
    assert r.code == 503 and b"npm --prefix frontend" in r.body


def test_datasets_list(run_server, make_ds):
    dss = {k: make_ds(k) for k in ("single", "multi", "bare")}
    (r,) = _fetch_all(run_server, dss, ["/api/v1/datasets/"])
    assert r.code == 200
    got = json.loads(r.body)
    assert [d["id"] for d in got] == ["single", "multi", "bare"]
    assert got == [json.loads(json.dumps(d.meta())) for d in dss.values()]
    assert got[1]["shape"] == [6, 9] and got[1]["n_poses"] == 2 and got[2]["inpaint"] is False


LAYERS = [("multi", "exx"), ("multi", "resid"), ("multi", "spotN1"), ("single", "total"), ("single", "stack1")]


def test_layer_endpoint(run_server, make_ds):
    dss = {k: make_ds(k) for k in ("single", "multi")}
    rs = _fetch_all(run_server, dss, [f"/api/v1/datasets/{d}/layers/{lid}" for d, lid in LAYERS])
    for (d, lid), r in zip(LAYERS, rs):
        a = dss[d].layers[lid].array()
        assert r.code == 200, (d, lid)
        assert r.headers["Content-Type"] == "application/octet-stream"
        assert json.loads(r.headers["X-Shape"]) == [6, 9]
        assert json.loads(r.headers["X-Range"]) == finite_range(a)
        got = np.frombuffer(r.body, "<f4").reshape(6, 9)
        np.testing.assert_array_equal(got, a)
    assert np.isnan(np.frombuffer(rs[0].body, "<f4")[4 * 9 + 2])        # NaN survives the trip


def test_layer_endpoint_inf_and_all_nan(run_server, make_ds):
    ds = make_ds("single")
    a = np.arange(54, dtype=np.float32).reshape(6, 9)
    a[0, 0], a[0, 1], a[0, 2] = np.inf, -np.inf, np.nan
    ds.add_layer("weird", Layer("weird", "images", lambda: a))
    ds.add_layer("nan", Layer("nan", "images", lambda: np.full((2, 3), np.nan)))
    r, rn = _fetch_all(run_server, {"single": ds}, ["/api/v1/datasets/single/layers/weird",
                                                    "/api/v1/datasets/single/layers/nan"])
    got = np.frombuffer(r.body, "<f4")
    # pin: +-inf are clipped to the float32 limits, NaN kept
    assert got[0] == np.finfo(np.float32).max and got[1] == -np.finfo(np.float32).max and np.isnan(got[2])
    assert np.array_equal(got[3:], a.ravel()[3:])
    assert json.loads(r.headers["X-Range"]) == finite_range(a)
    assert json.loads(rn.headers["X-Shape"]) == [2, 3] and json.loads(rn.headers["X-Range"]) == [0.0, 1.0]


def test_not_found(run_server, make_ds):
    rs = _fetch_all(run_server, {"single": make_ds("single")},
                    ["/api/v1/datasets/nope/layers/total", "/api/v1/datasets/single/layers/nope",
                     "/api/v1/datasets/nope/detector", "/api/v1/datasets/nope/overlay", "/api/nothing",
                     "/api/datasets/nope/detector/", "/api/v1/datasets/single/detector//"])
    assert [r.code for r in rs] == [404] * 7


@pytest.mark.parametrize("name", ["single", "multi", "bare"])
def test_detector_endpoint(run_server, synth, make_ds, name):
    ds = make_ds(name)
    (r,) = _fetch_all(run_server, {name: ds}, [f"/api/v1/datasets/{name}/detector"])
    assert r.code == 200 and r.headers["Content-Type"] == "application/octet-stream"
    assert len(r.body) == 5 * NPIX
    pac = np.frombuffer(r.body[:4 * NPIX], "<f4").reshape(SIG, SIG)
    codes = np.frombuffer(r.body[4 * NPIX:], np.uint8).reshape(SIG, SIG)
    if name == "bare":
        assert np.array_equal(pac, ds.dp(0, 6, 0, 9)[0]) and pac.any()        # no pacbed configured: the summed scan
        assert json.loads(r.headers["X-Frames"]) == [54, 54]
    else:
        assert np.array_equal(pac, ds.pacbed) and r.headers["X-Frames"] == "null"
    ref = np.zeros((SIG, SIG), np.uint8)
    ref[synth.mask] = 1
    ref[synth.stop] = 2                                                # beam stop wins over mask
    assert np.array_equal(codes, ref)
    assert (codes == 2).any() and (synth.mask & synth.stop).any()


def test_warmup_restores_shape(make_ds):
    ds = make_ds("multi")
    before = ds.virtual(np.ones((SIG, SIG), np.float32), False)
    warmup({"multi": ds, "single": make_ds("single")})
    assert ds.shape == (6, 9)
    assert np.array_equal(ds.virtual(np.ones((SIG, SIG), np.float32), False), before)
