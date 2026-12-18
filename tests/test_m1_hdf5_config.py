"""M5 gate: a new reader plugs in without changing the core. A v1 config with `[source] reader = "hdf5"`, two
poses (two datasets of one dense HDF5 file) on a 48x64 detector with scan shifts, dp_offsets, a partial grid and
mask + inpainting, loads through read_config -> Dataset and serves DP / virtual images / PACBED identical to an
independent numpy reference, also over HTTP and the WebSocket."""
import asyncio
import json
import struct

import numpy as np
import pytest
import scipy.sparse as sp
import tornado.httpclient
import tornado.httpserver
import tornado.testing
import tornado.websocket

from stemview.config import read_config
from stemview.data import Dataset
from stemview.server import detector_weight, make_app

h5py = pytest.importorskip("h5py")

SIG = (48, 64)
N_SIG = SIG[0] * SIG[1]
SHIFTS, OFFSETS, GRID = [[0, 0], [1, -2]], [[0, 0], [2, -1]], [1, 6, 0, 7]
NAVS = [(6, 7), (5, 8)]


class Ref:
    """Independent dense reference: gather-form inpainting, explicit pixel-by-pixel alignment."""

    def __init__(self, rng):
        self.vols = [rng.integers(0, 4, (*nav, *SIG)).astype(np.uint16) * (rng.random((*nav, *SIG)) < 0.05)
                     for nav in NAVS]
        self.mask = np.zeros(SIG, bool)
        self.mask[rng.integers(2, SIG[0] - 2, 12), rng.integers(2, SIG[1] - 2, 12)] = True
        self.mask[0, 5] = True
        self.mpix = np.flatnonzero(self.mask.ravel())
        for v in self.vols:                                              # hot garbage on masked pixels
            v.reshape(*v.shape[:2], -1)[..., self.mpix] = 50
        self.nbrs = {}
        for f in self.mpix:
            y, x = divmod(int(f), SIG[1])
            nb = [(y + dy) * SIG[1] + x + dx for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0))
                  if 0 <= y + dy < SIG[0] and 0 <= x + dx < SIG[1] and not self.mask[y + dy, x + dx]]
            self.nbrs[int(f)] = nb[:2] if len(nb) == 3 else nb          # dyadic weights: exact comparisons

    def W(self, order):
        rows, cols, vals = [], [], []
        for i, f in enumerate(order):
            nb = self.nbrs[int(f)]
            rows += [i] * len(nb); cols += nb; vals += [1 / len(nb)] * len(nb)
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(order), N_SIG), dtype=np.float32)

    def inpaint(self, flat):
        out = flat.copy()
        for f, nb in self.nbrs.items():
            out[f] = np.mean(flat[nb])
        return out

    @staticmethod
    def align(img, off):
        out = np.zeros_like(img)
        for y in range(SIG[0]):
            for x in range(SIG[1]):
                if 0 <= y - off[0] < SIG[0] and 0 <= x - off[1] < SIG[1]:
                    out[y - off[0], x - off[1]] = img[y, x]
        return out

    def frame(self, gy, gx):
        out = np.zeros(SIG)
        for k, v in enumerate(self.vols):
            y, x = gy + GRID[0] - SHIFTS[k][0], gx + GRID[2] - SHIFTS[k][1]
            if 0 <= y < v.shape[0] and 0 <= x < v.shape[1]:
                out += self.align(self.inpaint(v[y, x].astype(np.float64).ravel()).reshape(SIG), OFFSETS[k])
        return out

    def pacbed(self):
        return sum(self.align(self.inpaint(v.sum((0, 1), dtype=np.float64).ravel()).reshape(SIG), OFFSETS[k])
                   for k, v in enumerate(self.vols))


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("h5")
    rng = np.random.default_rng(5)
    ref = Ref(rng)
    with h5py.File(root / "scan.h5", "w") as f:
        for k, v in enumerate(ref.vols):
            f.create_dataset(f"pose{k}/data", data=v, chunks=(2, 3, *SIG), compression="gzip")
    order = rng.permutation(ref.mpix)
    stop = np.zeros(SIG, bool); stop[20:26, 28:36] = True
    np.savez(root / "prep.npz", mask=ref.mask, stop=stop, mask_idx=order)
    sp.save_npz(root / "W.npz", ref.W(order))
    for k, v in enumerate(ref.vols):
        np.save(root / f"pacbed{k}.npy", v.sum((0, 1), dtype=np.float64))
    np.savez(root / "maps.npz", total=np.arange(35, dtype=float).reshape(5, 7))
    cfgdir = root / "configs"
    cfgdir.mkdir()
    (cfgdir / "h5scan.toml").write_text(f"""schema = 1
name = "HDF5, two poses"
[source]
reader = "hdf5"
poses = ["../scan.h5:/pose0/data", "../scan.h5:/pose1/data"]
chunk_mb = 0.05                         # reader option -> open_hdf5(..., chunk_mb=0.05): forces tiled reads
[align]
scan_shifts = {SHIFTS}
dp_offsets = {OFFSETS}
grid = {GRID}
[calib]
centre = [23.5, 31.5]
k_per_px = 0.5
[correction]
mask = "../prep.npz:mask"
beam_stop = "../prep.npz:stop"
mask_idx = "../prep.npz:mask_idx"
inpaint = "../W.npz"
pacbed = ["../pacbed0.npy", "../pacbed1.npy"]
[[layer]]
id = "total"
name = "total"
array = "../maps.npz:total"
""")
    (cfg,) = read_config(cfgdir / "h5scan.toml")
    return ref, Dataset(cfg), stop


def test_hdf5_dataset_through_config(setup):
    ref, ds, stop = setup
    assert type(ds.poses[0]).__name__ == "HDF5Reader" and ds.poses[0].chunk_bytes == int(0.05 * (1 << 20))
    m = ds.meta()
    assert m["sig"] == [48, 64] and m["shape"] == [5, 7] and m["n_poses"] == 2 and m["inpaint"] is True
    assert np.array_equal(ds.pacbed, ref.pacbed().astype(np.float32))
    frames = {(gy, gx): ref.frame(gy, gx) for gy in range(5) for gx in range(7)}
    for (gy, gx), f in frames.items():
        dp, n = ds.dp(gy, gy + 1, gx, gx + 1)
        assert dp.shape == SIG and np.array_equal(dp, f.astype(np.float32)), (gy, gx)
    roi, n = ds.dp(1, 4, 2, 6)
    assert np.array_equal(roi, sum(frames[(gy, gx)] for gy in range(1, 4) for gx in range(2, 6)).astype(np.float32))
    w = (np.random.default_rng(1).integers(-8, 9, (2, *SIG)) / 8).astype(np.float32)
    img = ds.virtual(w, block=2)
    expect = np.array([[[(frames[(gy, gx)] * w[k]).sum() for gx in range(7)] for gy in range(5)] for k in range(2)])
    assert img.shape == (2, 5, 7) and np.array_equal(img, expect.astype(np.float32))
    assert np.array_equal(ds.virtual(w[1]), img[1])


def _unpack(msg):
    (hlen,) = struct.unpack_from("<I", msg, 0)
    return json.loads(msg[4:4 + hlen].decode()), msg[4 + hlen:]


def test_hdf5_dataset_over_http_and_ws(setup):
    ref, ds, stop = setup
    det = {"kind": "ring", "r0": 4, "r1": 15}

    async def main():
        sock, port = tornado.testing.bind_unused_port()
        server = tornado.httpserver.HTTPServer(make_app({ds.id: ds}))
        server.add_sockets([sock])
        client = tornado.httpclient.AsyncHTTPClient(force_instance=True)
        base = f"127.0.0.1:{port}/api/v1/datasets/"
        try:
            listing = json.loads((await client.fetch("http://" + base)).body)
            detector = (await client.fetch(f"http://{base}{ds.id}/detector")).body
            conn = await tornado.websocket.websocket_connect(f"ws://{base}{ds.id}/ws")
            await conn.write_message(json.dumps(dict(op="dp", rid=1, y0=2, y1=3, x0=3, x1=4)))
            dp = _unpack(await conn.read_message())
            await conn.write_message(json.dumps(dict(op="virtual", rid=2, det=det)))
            msgs = [_unpack(await conn.read_message())]
            while not msgs[-1][0]["final"]:
                msgs.append(_unpack(await conn.read_message()))
            conn.close()
            return listing, detector, dp, msgs[-1]
        finally:
            client.close()
            server.stop()
            await server.close_all_connections()

    listing, detector, (dh, dpay), (vh, vpay) = asyncio.run(asyncio.wait_for(main(), 60))
    assert listing[0]["sig"] == [48, 64] and listing[0]["name"] == "HDF5, two poses"
    assert len(detector) == 5 * N_SIG
    assert np.array_equal(np.frombuffer(detector[:4 * N_SIG], "<f4").reshape(SIG), ref.pacbed().astype(np.float32))
    codes = np.frombuffer(detector[4 * N_SIG:], np.uint8).reshape(SIG)
    assert np.array_equal(codes == 1, ref.mask & ~stop) and np.array_equal(codes == 2, stop)
    img = np.zeros(N_SIG, np.float32)
    assert dh["op"] == "dp" and dh["enc"] == "sparse" and dh["n"] == 2
    idx = np.frombuffer(dpay[:4 * dh["nnz"]], "<u4")
    img[idx] = np.frombuffer(dpay[4 * dh["nnz"]:], "<f4")
    assert np.array_equal(img.reshape(SIG), ref.frame(2, 3).astype(np.float32))
    w = detector_weight(det, ds)
    expect = np.array([[(ref.frame(gy, gx) * w).sum() for gx in range(7)] for gy in range(5)], np.float32)
    assert vh["final"] and vh["names"] == ["virtual: ring 4-15 px (2-8 mrad)"]
    assert np.array_equal(np.frombuffer(vpay, "<f4").reshape(5, 7), expect)


def test_cache_key_covers_location_and_options(tmp_path):
    """Same file, same id: a different internal path or reader option is different data -> different key."""
    a = np.random.default_rng(0).integers(0, 5, (8, 8, 8, 8)).astype(np.uint16)
    with h5py.File(tmp_path / "f.h5", "w") as f:
        f.create_dataset("a", data=a)
        f.create_dataset("b", data=a[::-1].copy())

    def key(pose, **opts):
        cfg = {"schema": 1, "id": "same", "source": {"reader": "hdf5", "poses": [pose], **opts}}
        return Dataset(cfg).virtual_key(np.ones((8, 8), np.float32))

    loc = str(tmp_path / "f.h5")
    k = key(loc + ":/a")
    assert k == key(loc + ":/a")
    assert k != key(loc + ":/b")
    assert k != key(loc + ":/a", axes="sy sx ny nx")
    ds = Dataset({"schema": 1, "id": "same", "source": {"reader": "hdf5", "poses": [loc + ":/a"]}})
    assert ds.fingerprint["reader"] == "hdf5" and ds.fingerprint["poses"][0]["files"][0][0] == loc


def test_pacbed_shape_is_exact(setup, tmp_path):
    """A transposed (sx, sy) PACBED on a non-square detector has the right size but must be rejected."""
    ref, ds, stop = setup
    root = ds.cfg.source.poses[0].split(":/")[0].rsplit("/", 1)[0]
    np.save(tmp_path / "pacT.npy", ref.pacbed().T)
    cfg = {"schema": 1, "id": "t", "source": {"reader": "hdf5", "poses": [f"{root}/scan.h5:/pose0/data"]},
           "correction": {"pacbed": str(tmp_path / "pacT.npy")}}
    from stemview.config import ConfigError
    with pytest.raises(ConfigError, match=r"correction.pacbed: shape \(64, 48\), the detector is \(48, 64\)"):
        Dataset(cfg)


def test_align_arrays_from_files_must_be_integers(setup, tmp_path):
    ref, ds, stop = setup
    root = ds.cfg.source.poses[0].split(":/")[0].rsplit("/", 1)[0]
    np.savez(tmp_path / "align.npz", shifts=np.array([[0, 0], [1.4, -2]]))
    cfg = {"schema": 1, "id": "t", "align": {"scan_shifts": str(tmp_path / "align.npz") + ":shifts"},
           "source": {"reader": "hdf5", "poses": [f"{root}/scan.h5:/pose0/data", f"{root}/scan.h5:/pose1/data"]}}
    from stemview.config import ConfigError
    with pytest.raises(ConfigError, match="align: scan_shifts must be whole numbers"):
        Dataset(cfg)
