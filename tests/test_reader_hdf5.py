"""stemview.readers.hdf5: dense HDF5 / EMD reader against the Reader reference semantics (check_reader).

Every layout is written with h5py into tmp_path from a small dense (ny, nx, sy, sx) volume; the reader must
reproduce ArrayReader on it. The EMD layouts mirror what the writers produce (attribute names/types, dim vectors):
legacy Berkeley EMD from py4DSTEM <= 0.12 (``io/datastructure/datacube.py: save_datacube_group``), py4DSTEM 0.13
(``io/legacy/legacy13/v13_emd_classes/io.py``) and emdfile / py4DSTEM >= 0.14 (``emdfile/classes/{node,array,
metadata}.py``, ``emdfile/utils.py: _write_header``).
"""
from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from stemview.readers import Reader, available_readers, open_reader
from stemview.readers.hdf5 import HDF5Reader, _file_calib, open_hdf5  # imports without h5py; opening needs it
from stemview.readers.testing import ArrayReader, check_reader

h5py = pytest.importorskip("h5py")

NAV = (7, 9)
SIG = (48, 64)          # non-square detector throughout


def _volume(nav=NAV, sig=SIG, dtype=np.uint16, seed=1):
    rng = np.random.default_rng(seed)
    vol = rng.poisson(3.0, size=nav + sig)
    vol[..., sig[0] // 2 - 2:sig[0] // 2 + 2, sig[1] // 2 - 2:sig[1] // 2 + 2] += 500   # a bright "central disk"
    vol[2, 5] = 0                                                                   # an empty frame
    return vol.astype(dtype)


@pytest.fixture(scope="module")
def dense():
    return _volume()


def _h5(tmp_path, name="scan.h5"):
    return h5py.File(tmp_path / name, "w")


# --------------------------------------------------------------------------- writers for the EMD layouts
def _write_emd_legacy(f, vol, *, name="datacube_0", order=("R_x", "R_y", "Q_x", "Q_y")):
    """py4DSTEM <= 0.12: /4DSTEM_experiment/data/datacubes/<name>, emd_group_type 1, full dim1..dim4 vectors."""
    top = f.require_group("4DSTEM_experiment")
    top.attrs.create("emd_group_type", 2)
    top.attrs.create("version_major", "0")
    top.attrs.create("version_minor", "12")
    for sub in ("datacubes", "diffractionslices", "realslices"):
        top.require_group(f"data/{sub}")
    top.require_group("metadata")
    g = top["data/datacubes"].create_group(name)
    g.attrs.create("emd_group_type", 1)
    g.create_dataset("data", data=vol)
    for i, n in enumerate(order):
        d = g.create_dataset(f"dim{i + 1}", data=np.arange(vol.shape[i], dtype=np.float32))
        d.attrs.create("name", np.bytes_(n))
        d.attrs.create("units", np.bytes_("[pix]"))
    # a 2D EMD array next to it (a diffraction slice) must not count as a candidate
    s = top["data/diffractionslices"].create_group("pacbed")
    s.attrs.create("emd_group_type", 1)
    s.create_dataset("data", data=vol.sum((0, 1)))
    for i in range(2):
        s.create_dataset(f"dim{i + 1}", data=np.arange(vol.shape[2 + i]))
    return f"/4DSTEM_experiment/data/datacubes/{name}/data"


def _write_md_item(grp, k, v):
    """emdfile Metadata._save_item for the value types used here."""
    if v is None:
        d = grp.create_dataset(k, data=b"_None")
        d.attrs["type"] = b"None"
    elif isinstance(v, str):
        d = grp.create_dataset(k, data=v.encode())
        d.attrs["type"] = b"string"
    elif isinstance(v, bool):
        d = grp.create_dataset(k, data=v, dtype=bool)
        d.attrs["type"] = b"bool"
    elif isinstance(v, (int, float)):
        d = grp.create_dataset(k, data=v, dtype=type(v))
        d.attrs["type"] = b"number"
    else:
        d = grp.create_dataset(k, data=v, dtype=v.dtype)
        d.attrs["type"] = b"array"


CAL = {"Q_pixel_size": 0.44, "R_pixel_size": 1.5, "Q_pixel_units": "mrad", "R_pixel_units": "nm",
       "QR_flip": False, "QR_rotation_degrees": 1.5, "ellipse": None}


def _write_emdfile(f, vol, *, root="datacube_root", name="datacube", header=True):
    """emdfile (py4DSTEM >= 0.14): file header, root group with the Calibration in its metadatabundle, DataCube
    array node with data + linear dim0..dim3 stored as [start, start + step]."""
    if header:
        f.attrs.create("emd_group_type", "file")
        f.attrs.create("version_major", 1)
        f.attrs.create("version_minor", 0)
        f.attrs.create("UUID", str(uuid.uuid4()))
        f.attrs.create("authoring_program", "py4DSTEM")
        f.attrs.create("authoring_user", "")
    r = f.require_group(root)
    r.attrs.create("emd_group_type", "root")
    r.attrs.create("python_class", "Root")
    if "metadatabundle" not in r:
        mb = r.create_group("metadatabundle")
        mb.attrs.create("emd_group_type", "metadatabundle")
        cal = mb.create_group("calibration")
        cal.attrs.create("emd_group_type", "metadata")
        cal.attrs.create("python_class", "Calibration")
        for k, v in CAL.items():
            _write_md_item(cal, k, v)
        _write_md_item(cal, "qx0", np.zeros(vol.shape[:2]))           # per-position arrays are not scalars
    g = r.create_group(name)
    g.attrs.create("emd_group_type", "array")
    g.attrs.create("python_class", "DataCube")
    g.create_dataset("data", data=vol).attrs.create("units", "pixel intensity")
    for i, (n, step, u) in enumerate([("Rx", 1.5, "nm"), ("Ry", 1.5, "nm"),
                                      ("Qx", 0.44, "mrad"), ("Qy", 0.44, "mrad")]):
        d = g.create_dataset(f"dim{i}", data=np.array([0.0, step]))
        d.attrs.create("name", n)
        d.attrs.create("units", u)
    return f"/{root}/{name}/data"


def _write_py4dstem13(f, vol):
    """py4DSTEM 0.13: root group (emd_group_type 'root', version 0.13), array group with emd_group_type 1,
    py4dstem_class, dim0..dim3 and its calibration in _metadata."""
    r = f.create_group("4DSTEM")
    r.attrs.create("emd_group_type", "root")
    r.attrs.create("version_major", 0)
    r.attrs.create("version_minor", 13)
    g = r.create_group("datacube")
    g.attrs.create("emd_group_type", 1)
    g.attrs.create("py4dstem_class", "DataCube")
    g.create_dataset("data", data=vol).attrs.create("units", "pixel intensity")
    for i, n in enumerate(("Rx", "Ry", "Qx", "Qy")):
        d = g.create_dataset(f"dim{i}", data=np.array([0, 1]))
        d.attrs.create("name", n)
        d.attrs.create("units", "pixels")
    md = g.create_group("_metadata/calibration")
    md.attrs.create("emd_group_type", 0)
    md.attrs.create("py4dstem_class", "Calibration")
    _write_md_item(md, "Q_pixel_size", 0.5)
    _write_md_item(md, "Q_pixel_units", "A^-1")
    return "/4DSTEM/datacube/data"


# --------------------------------------------------------------------------- layouts that must pass check_reader
def test_plain_dataset_autodiscovered(tmp_path, dense):
    with _h5(tmp_path) as f:
        f.create_dataset("entry/instrument/frames", data=dense)
        f.create_dataset("entry/haadf", data=dense.sum((2, 3)))           # 2D: ignored
    r = open_hdf5(str(tmp_path / "scan.h5"))
    assert isinstance(r, Reader) and r.sparse is False
    assert r.dataset == "/entry/instrument/frames"
    assert r.metadata["format"] == "hdf5" and r.metadata["axes"] == "ny nx sy sx"
    assert r.metadata["axes_source"] == "default" and r.metadata["chunks"] is None
    check_reader(r, dense)
    r.close()


def test_explicit_internal_path(tmp_path, dense):
    other = _volume(seed=7)
    with _h5(tmp_path) as f:
        f.create_dataset("a/frames", data=other)
        f.create_dataset("b/frames", data=dense)
    p = tmp_path / "scan.h5"
    for r in (open_hdf5(f"{p}:/b/frames"), open_hdf5(f"{p}:b/frames"), open_hdf5(str(p), dataset="/b/frames"),
              open_hdf5(f"{p}:/b"), open_hdf5(f"{p}:/b/frames", dataset="b/frames")):   # a group = search there
        assert r.dataset == "/b/frames"
        check_reader(r, dense)
        r.close()


@pytest.mark.parametrize("axes", ["sy sx ny nx", "nx ny sx sy", "ny nx sx sy", "nx ny sy sx", "sx sy nx ny",
                                  "ny sy nx sx", ["SY", "SX", "NY", "NX"], "sy,sx,ny,nx"])
def test_transposed_axes(tmp_path, dense, axes):
    toks = axes.replace(",", " ").split() if isinstance(axes, str) else [t.lower() for t in axes]
    perm = [("ny", "nx", "sy", "sx").index(t) for t in toks]                 # disk axis i = canonical perm[i]
    with _h5(tmp_path) as f:
        f.create_dataset("data", data=np.ascontiguousarray(dense.transpose(perm)), chunks=True)
    r = open_hdf5(str(tmp_path / "scan.h5"), axes=axes)
    assert r.nav_shape == NAV and r.sig_shape == SIG
    assert r.metadata["axes_source"] == "option" and r.axes == tuple(toks)
    check_reader(r, dense)


def test_emd_legacy_py4dstem012(tmp_path, dense):
    with _h5(tmp_path) as f:
        path = _write_emd_legacy(f, dense)
    r = open_hdf5(str(tmp_path / "scan.h5"))
    assert r.dataset == path and r.metadata["format"] == "emd-legacy"
    dims = r.metadata["dims"]
    assert [dims[a]["name"] for a in ("ny", "nx", "sy", "sx")] == ["R_x", "R_y", "Q_x", "Q_y"]
    assert dims["sy"] == {"name": "Q_x", "units": "[pix]", "origin": 0.0, "step": 1.0}
    check_reader(r, dense)


def test_emd_dim_names_set_axis_order(tmp_path, dense):
    # detector-major EMD array: the dim names say so, no axes option needed
    with _h5(tmp_path) as f:
        _write_emd_legacy(f, np.ascontiguousarray(dense.transpose(2, 3, 0, 1)), order=("Q_x", "Q_y", "R_x", "R_y"))
    r = open_hdf5(str(tmp_path / "scan.h5"))
    assert r.axes == ("sy", "sx", "ny", "nx") and r.metadata["axes_source"] == "dim names"
    check_reader(r, dense)
    # an explicit option wins over the names
    with pytest.raises(AssertionError):
        check_reader(open_hdf5(str(tmp_path / "scan.h5"), axes="ny nx sy sx"), dense)


def test_emdfile_py4dstem014(tmp_path, dense):
    with _h5(tmp_path) as f:
        path = _write_emdfile(f, dense)
        f.create_dataset("scratch/other4d", data=dense[:2, :2])       # EMD arrays take precedence over plain 4D
    r = open_hdf5(str(tmp_path / "scan.h5"))
    assert r.dataset == path
    md = r.metadata
    assert md["format"] == "emd-1.0" and md["python_class"] == "DataCube"
    assert md["dims"]["ny"] == {"name": "Rx", "units": "nm", "origin": 0.0, "step": pytest.approx(1.5)}
    assert md["dims"]["sx"]["units"] == "mrad" and md["dims"]["sx"]["step"] == pytest.approx(0.44)
    cal = md["calibration"]
    assert cal == {k: v for k, v in CAL.items() if v is not None}          # scalars only; "_None" and arrays dropped
    assert isinstance(cal["QR_flip"], bool) and isinstance(cal["Q_pixel_units"], str)
    check_reader(r, dense)
    # the node group itself works as location
    r2 = open_hdf5(f"{tmp_path / 'scan.h5'}:/datacube_root/datacube")
    assert r2.dataset == path
    check_reader(r2, dense)


def test_py4dstem013(tmp_path, dense):
    with _h5(tmp_path) as f:
        path = _write_py4dstem13(f, dense)
    r = open_hdf5(str(tmp_path / "scan.h5"))
    assert r.dataset == path and r.metadata["format"] == "py4dstem-0.13"
    assert r.metadata["calibration"] == {"Q_pixel_size": 0.5, "Q_pixel_units": "A^-1"}
    assert r.metadata["dims"]["sx"]["name"] == "Qy"
    check_reader(r, dense)


def test_hspy_axes_metadata(tmp_path, dense):
    with _h5(tmp_path) as f:
        f.attrs["file_format"] = "HyperSpy"
        g = f.create_group("Experiments/__unnamed__")
        g.create_dataset("data", data=dense)
        for i, (n, s, u) in enumerate([("y", 2.0, "nm"), ("x", 2.0, "nm"), ("ky", 0.1, "1/nm"),
                                       ("kx", 0.1, "1/nm")]):
            a = g.create_group(f"axis-{i}").attrs
            a["name"], a["scale"], a["offset"], a["units"], a["navigate"] = n, s, 0.0, u, i < 2
    r = open_hdf5(str(tmp_path / "scan.h5"))
    assert r.metadata["format"] == "hspy"
    assert r.metadata["dims"]["sy"] == {"name": "ky", "units": "1/nm", "origin": 0.0, "step": 0.1}
    check_reader(r, dense)


@pytest.mark.parametrize("chunks", [(1, 1, *SIG), (2, 3, *SIG), (3, 9, 16, 32), (7, 1, 48, 64)])
@pytest.mark.parametrize("compression", ["gzip", "lzf"])
def test_chunked_compressed(tmp_path, dense, chunks, compression):
    with _h5(tmp_path) as f:
        f.create_dataset("data", data=dense, chunks=chunks, compression=compression, shuffle=True)
    r = open_hdf5(str(tmp_path / "scan.h5"))
    assert r.metadata["chunks"] == chunks and r.metadata["compression"] == compression
    check_reader(r, dense)
    # a budget of ~2.5 frames forces sub-chunk tiles for every chunk shape
    check_reader(open_hdf5(str(tmp_path / "scan.h5"), chunk_mb=2.5 * dense[0, 0].nbytes / 2**20), dense)


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float32, np.float64, ">u2"])
def test_dtypes(tmp_path, dtype):
    vol = _volume(dtype=dtype)
    with _h5(tmp_path) as f:
        f.create_dataset("data", data=vol)
    r = open_hdf5(str(tmp_path / "scan.h5"))
    assert r.dtype == np.dtype(dtype)
    check_reader(r, vol)


# --------------------------------------------------------------------------- memory budget / tiling
class _Spy:
    """Wraps reader._read and records every tile."""

    def __init__(self, reader):
        self.tiles = []
        self._read = reader._read
        reader._read = self

    def __call__(self, ya, yb, xa, xb):
        self.tiles.append((ya, yb, xa, xb))
        return self._read(ya, yb, xa, xb)


@pytest.mark.parametrize("frames", [1, 2.5, 7, 13, 30, 1000])
@pytest.mark.parametrize("chunks", [None, (2, 3, *SIG), (3, 4, 24, 32)])
def test_memory_budget_respected(tmp_path, dense, frames, chunks):
    with _h5(tmp_path) as f:
        f.create_dataset("data", data=dense, chunks=chunks, compression="gzip" if chunks else None)
    frame = dense[0, 0].nbytes
    r = open_hdf5(str(tmp_path / "scan.h5"), chunk_mb=frames * frame / 2**20, mmap=False)    # not the mapped path
    spy = _Spy(r)
    ref = ArrayReader(dense)
    rng = np.random.default_rng(3)
    w = np.ascontiguousarray(rng.standard_normal((2, r.n_sig)), np.float32)
    for rect in [(0, NAV[0], 0, NAV[1]), (1, 6, 2, 8), (-3, 4, 5, 12), (3, 4, 4, 5)]:
        spy.tiles.clear()
        acc, n = r.sum_frames(*rect)
        racc, rn = ref.sum_frames(*rect)
        assert n == rn and np.allclose(acc, racc)
        sum_tiles = list(spy.tiles)
        spy.tiles.clear()
        y0, y1, x0, x1 = rect
        out = np.zeros((2, y1 - y0, x1 - x0), np.float32)
        rout = out.copy()
        r.virtual_rows(w, *rect, out)
        ref.virtual_rows(w, *rect, rout)
        np.testing.assert_allclose(out, rout, rtol=1e-5, atol=1e-3)
        for tiles, cost in ((sum_tiles, frame), (spy.tiles, frame * 3)):     # uint16 + float32 copy = 3x
            a, b, c, d = max(y0, 0), min(y1, NAV[0]), max(x0, 0), min(x1, NAV[1])
            covered = np.zeros(NAV, int)
            for ya, yb, xa, xb in tiles:
                m = (yb - ya) * (xb - xa)
                assert m == 1 or m * cost <= r.chunk_bytes, (rect, (ya, yb, xa, xb), m)
                covered[ya:yb, xa:xb] += 1
                if chunks:          # a tile spanning several chunks starts and ends on chunk edges (or the rect's)
                    for lo, hi, first, last, ch in ((ya, yb, a, b, chunks[0]), (xa, xb, c, d, chunks[1])):
                        if lo // ch != (hi - 1) // ch:
                            assert (lo == first or lo % ch == 0) and (hi == last or hi % ch == 0), (rect, lo, hi)
            expect = np.zeros(NAV, int)
            expect[a:b, c:d] = 1
            assert np.array_equal(covered, expect), rect                    # every frame read exactly once


def test_full_width_bands_when_budget_allows(tmp_path, dense):
    with _h5(tmp_path) as f:
        f.create_dataset("data", data=dense, chunks=(2, 3, *SIG))
    r = open_hdf5(str(tmp_path / "scan.h5"), chunk_mb=4 * NAV[1] * dense[0, 0].nbytes / 2**20)
    spy = _Spy(r)
    r.sum_frames(1, 7, 0, 9)
    assert spy.tiles == [(1, 4, 0, 9), (4, 7, 0, 9)]     # 4-row bands on the chunk grid: the first one is clipped


def test_threads_share_one_reader(tmp_path, dense):
    with _h5(tmp_path) as f:
        f.create_dataset("data", data=dense, chunks=(2, 3, *SIG), compression="gzip")
    r = open_hdf5(str(tmp_path / "scan.h5"), chunk_mb=0.05)
    ref = ArrayReader(dense)
    rng = np.random.default_rng(5)
    rects = [tuple(sorted(rng.integers(-2, 10, 2))) + tuple(sorted(rng.integers(-2, 12, 2))) for _ in range(40)]
    w = np.ascontiguousarray(rng.standard_normal((3, r.n_sig)), np.float32)
    barrier = threading.Barrier(4)

    def job(rect):
        y0, y1, x0, x1 = rect
        acc, n = r.sum_frames(*rect)
        out = np.zeros((3, max(y1 - y0, 0), max(x1 - x0, 0)), np.float32)
        r.virtual_rows(w, *rect, out)
        return acc, n, out

    def first(rect):
        barrier.wait()
        return job(rect)

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(first, rects[:4])) + list(ex.map(job, rects[4:]))
    for rect, (acc, n, out) in zip(rects, results):
        racc, rn = ref.sum_frames(*rect)
        assert n == rn and np.allclose(acc, racc)
        rout = np.zeros_like(out)
        ref.virtual_rows(w, *rect, rout)
        np.testing.assert_allclose(out, rout, rtol=1e-5, atol=1e-3)


# --------------------------------------------------------------------------- registry, errors, lifecycle
def test_registry(tmp_path, dense):
    with _h5(tmp_path) as f:
        f.create_dataset("data", data=dense)
    assert "hdf5" in available_readers()
    r = open_reader("hdf5", f"{tmp_path / 'scan.h5'}:/data", chunk_mb=1)
    assert isinstance(r, HDF5Reader) and r.chunk_bytes == 1 << 20
    check_reader(r, dense)


def test_no_4d_data(tmp_path, dense):
    with _h5(tmp_path) as f:
        f.create_dataset("a", data=dense.reshape(-1, *SIG))
        f.create_dataset("b", data=dense.reshape(-1, *SIG))
        f.create_dataset("image", data=dense.sum((2, 3)))
    with pytest.raises(LookupError, match="no 4D dataset") as e:
        open_hdf5(str(tmp_path / "scan.h5"))
    assert "/a" in str(e.value) and "/b" in str(e.value) and "/image" not in str(e.value)
    with pytest.raises(ValueError, match="4D .* or 3D"):
        open_hdf5(f"{tmp_path / 'scan.h5'}:/image")


@pytest.mark.parametrize("kw", [{}, dict(chunks=(4, *SIG), compression="gzip"), dict(chunks=(1, 24, 32))])
def test_frame_stack(tmp_path, dense, kw):
    """A 3D stack is a scan once its shape is known; contiguous ones are mapped, chunked ones read in blocks."""
    with _h5(tmp_path) as f:
        f.create_dataset("entry/data", data=dense.reshape(-1, *SIG), **kw)
    p = str(tmp_path / "scan.h5")
    r = open_reader("hdf5", p, scan=list(NAV), chunk_mb=0.05)
    assert r.metadata["mapped"] is r.can_step is (not kw) and r.metadata["scan_from"] == "option"
    check_reader(r, dense)
    check_reader(open_hdf5(p, scan=list(NAV), mmap=False), dense)
    fly = open_hdf5(p, scan=[NAV[0], NAV[1] - 2], flyback=2)
    check_reader(fly, dense[:, :-2])
    with pytest.raises(ValueError, match="63 frames"):
        open_hdf5(p)
    with pytest.raises(ValueError, match="axes"):
        open_hdf5(p, scan=list(NAV), axes="ny nx sy sx")


def test_scan_options_are_for_stacks(tmp_path, dense):
    with _h5(tmp_path) as f:
        f["data"] = dense
    with pytest.raises(ValueError, match="3D stacks"):
        open_hdf5(str(tmp_path / "scan.h5"), scan=[7, 9])


def test_calibration_from_the_file(tmp_path, dense):
    """What a dataset uses when its config is silent, in the units a config uses."""
    with _h5(tmp_path) as f:
        _write_emdfile(f, dense)
    assert open_hdf5(str(tmp_path / "scan.h5")).metadata["calib"] == dict(k_per_px=0.44, k_unit="mrad", scan_step=1.5,
                                                                          scan_unit="nm")
    base = {"calibration": {"Q_pixel_size": 0.02, "Q_pixel_units": "A^-1", "R_pixel_size": 5, "R_pixel_units": "A"}}
    c = _file_calib(base)
    assert c == dict(k_per_px=pytest.approx(0.2), k_unit="1/nm", scan_step=0.5, scan_unit="nm")
    dims = lambda k, u, k2=None: {t: dict(step=s, units=u) for t, s in (("sy", k), ("sx", k2 or k))}     # noqa: E731
    assert _file_calib({"dims": dims(0.1, r"$A^{-1}$")}) == dict(k_per_px=pytest.approx(1.0), k_unit="1/nm")
    assert _file_calib({"dims": dims(-0.1, "1/nm")})["k_per_px"] == 0.1
    for none in ({}, {"dims": dims(1, "[pix]")}, {"dims": dims(0.1, "1/nm", 0.2)}, {"dims": dims(0.0, "mrad")},
                 {"calibration": {"Q_pixel_size": 1, "Q_pixel_units": "pixels"}}):
        assert _file_calib(none) == {}


def test_two_candidates(tmp_path, dense):
    with _h5(tmp_path) as f:
        f.create_dataset("a", data=dense)
        f.create_dataset("g/b", data=dense[:3])
    with pytest.raises(LookupError, match="2 4D datasets") as e:
        open_hdf5(str(tmp_path / "scan.h5"))
    msg = str(e.value)
    assert "/a" in msg and "/g/b" in msg and "dataset" in msg and "(3, 9, 48, 64)" in msg


def test_two_emd_arrays(tmp_path, dense):
    with _h5(tmp_path) as f:
        _write_emdfile(f, dense, name="cube_a")
        _write_emdfile(f, dense, name="cube_b", header=False)
    with pytest.raises(LookupError, match="2 EMD 4D arrays") as e:
        open_hdf5(str(tmp_path / "scan.h5"))
    assert "/datacube_root/cube_a/data" in str(e.value) and "/datacube_root/cube_b/data" in str(e.value)
    r = open_hdf5(str(tmp_path / "scan.h5"), dataset="/datacube_root/cube_b")
    assert r.dataset == "/datacube_root/cube_b/data" and r.metadata["calibration"]["Q_pixel_units"] == "mrad"


def test_bad_locations_and_options(tmp_path, dense):
    with _h5(tmp_path) as f:
        f.create_dataset("data", data=dense)
        f.create_dataset("cplx", data=np.zeros((2, 2, 2, 2), np.complex64))
    p = tmp_path / "scan.h5"
    with pytest.raises(FileNotFoundError):
        open_hdf5(str(tmp_path / "missing.h5"))
    with pytest.raises(KeyError, match="nope"):
        open_hdf5(f"{p}:/nope")
    with pytest.raises(ValueError, match="twice"):
        open_hdf5(f"{p}:/data", dataset="/other")
    with pytest.raises(ValueError, match="axes"):
        open_hdf5(f"{p}:/data", axes="ny nx sy")
    with pytest.raises(ValueError, match="axes"):
        open_hdf5(f"{p}:/data", axes="ny ny sy sx")
    with pytest.raises(ValueError, match="chunk_mb"):
        open_hdf5(f"{p}:/data", chunk_mb=0)
    with pytest.raises(TypeError, match="dtype"):
        open_hdf5(f"{p}:/cplx")
    with pytest.raises(TypeError):
        open_hdf5(f"{p}:/data", bogus=1)                                     # unknown [source] keys are errors


def test_weights_shape_checked_and_close(tmp_path, dense):
    with _h5(tmp_path) as f:
        f.create_dataset("data", data=dense)
    with open_hdf5(str(tmp_path / "scan.h5")) as r:
        with pytest.raises(ValueError, match="weights"):
            r.virtual_rows(np.zeros((1, 10), np.float32), 0, 1, 0, 1, np.zeros((1, 1, 1), np.float32))
        assert "HDF5Reader" in repr(r)
    assert not r._file.id.valid                                              # closed by the context manager


# --------------------------------------------------------------------------- mapped (contiguous) data
def test_contiguous_data_is_mapped(tmp_path, dense):
    with _h5(tmp_path) as f:
        f["data"] = dense
    r, slow = open_hdf5(str(tmp_path / "scan.h5")), open_hdf5(str(tmp_path / "scan.h5"), mmap=False)
    assert r.metadata["mapped"] and r.can_step and not slow.metadata["mapped"] and not slow.can_step
    check_reader(r, dense)
    check_reader(slow, dense)


def test_only_frame_major_contiguous_data_is_mapped(tmp_path, dense):
    """A detector-major file is contiguous too, but its frames are not; chunked data has no single offset."""
    with _h5(tmp_path) as f:
        f["data"] = dense.transpose(2, 3, 0, 1)
    r = open_hdf5(str(tmp_path / "scan.h5"), axes="sy sx ny nx")
    assert r._ds.id.get_offset() is not None and not r.metadata["mapped"]
    check_reader(r, dense)
    with h5py.File(tmp_path / "chunked.h5", "w") as f:
        f.create_dataset("data", data=dense, chunks=(1, 1, *SIG))
    r = open_hdf5(str(tmp_path / "chunked.h5"))
    assert not r.metadata["mapped"]
    check_reader(r, dense)


def test_external_link_maps_the_file_that_holds_the_data(tmp_path, dense):
    with h5py.File(tmp_path / "target.h5", "w") as f:
        f["pad"] = np.arange(5000)
        f["data"] = dense
    with _h5(tmp_path) as f:
        f["data"] = h5py.ExternalLink("target.h5", "/data")
    r = open_hdf5(f"{tmp_path / 'scan.h5'}:/data")
    assert r.metadata["mapped"]
    check_reader(r, dense)


def test_integers_with_unusual_precision_are_not_mapped(tmp_path):
    """h5py calls a 12-bit integer uint16; its bytes only mean that after HDF5 has converted them."""
    v = np.random.default_rng(0).integers(0, 4096, (3, 4, 8, 8)).astype(np.uint16)
    t = h5py.h5t.STD_U16LE.copy()
    t.set_precision(12)
    t.set_offset(4)
    with _h5(tmp_path) as f:
        d = h5py.h5d.create(f.id, b"data", t, h5py.h5s.create_simple(v.shape))
        d.write(h5py.h5s.ALL, h5py.h5s.ALL, v)
    r = open_hdf5(str(tmp_path / "scan.h5"))
    assert r._ds.id.get_offset() is not None and not r.metadata["mapped"]
    check_reader(r, v)


def test_data_at_an_odd_offset_is_mapped(tmp_path, dense):
    with _h5(tmp_path) as f:
        f["first"] = np.zeros(3, np.uint8)
        f["data"] = dense
    r = open_hdf5(str(tmp_path / "scan.h5"))
    r.warmup()
    assert r._ds.id.get_offset() % 2 == 1 and r.can_step
    check_reader(r, dense)
