"""stemview.readers.raw_csr against the Reader contract (non-512, non-square detectors, both row pointers)."""
import numpy as np
import pytest

from m1_helpers import random_volume, write_raw_csr
from stemview.readers import Reader, available_readers, open_reader
from stemview.readers.raw_csr import RawCSRReader, open_raw_csr
from stemview.readers.testing import check_reader

SIG = (24, 20)


@pytest.fixture(scope="module")
def vol():
    return random_volume(np.random.default_rng(1), (5, 7), SIG, per_frame=60, empty=[(0, 0), (3, 2)])


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("dtypes", [("<i8", "<u4", "<u2"), ("<u4", "<i4", "<u4"), ("<i8", "<u2", "<f4")])
def test_conformance(tmp_path, vol, short, dtypes):
    ip, ix, dv = dtypes
    toml = write_raw_csr(tmp_path, "p", vol, short=short, indptr=ip, indices=ix, data=dv)
    r = open_raw_csr(str(toml))
    assert isinstance(r, Reader) and r.sparse is True
    assert r.idx.dtype == np.dtype(ix) and r.val.dtype == np.dtype(dv)
    check_reader(r, vol)


def test_entry_point_and_absolute_paths(tmp_path, vol, monkeypatch):
    assert "raw_csr" in available_readers()
    toml = write_raw_csr(tmp_path / "d", "p", vol, relative=False)
    monkeypatch.chdir(tmp_path)
    r = open_reader("raw_csr", str(toml))
    assert isinstance(r, RawCSRReader) and r.nav_shape == (5, 7) and r.sig_shape == SIG
    assert len(r.files) == 4 and r.files[0] == str(toml)
    with pytest.raises(TypeError, match="no options"):
        open_reader("raw_csr", str(toml), chunk=3)


def test_k_detectors_equal_separate_calls(tmp_path, vol):
    """K>1 kernel: every detector bit-identical to its own K=1 pass (same float64 event order)."""
    r = open_raw_csr(str(write_raw_csr(tmp_path, "p", vol)))
    w = np.random.default_rng(2).standard_normal((3, SIG[0] * SIG[1])).astype(np.float32)
    out = np.zeros((3, 4, 9), np.float32)
    r.virtual_rows(w, 1, 5, -1, 8, out)
    for k in range(3):
        one = np.zeros((1, 4, 9), np.float32)
        r.virtual_rows(w[k:k + 1], 1, 5, -1, 8, one)
        assert np.array_equal(out[k], one[0])
    assert not out[:, :, 0].any() and not out[:, :, 8].any()          # columns -1 and 7 are outside the scan


def test_empty_scan(tmp_path):
    vol = np.zeros((2, 3, 4, 5), np.float32)
    r = open_raw_csr(str(write_raw_csr(tmp_path, "e", vol)))
    check_reader(r, vol)


def test_bad_descriptors(tmp_path, vol):
    toml = write_raw_csr(tmp_path, "p", vol)
    text = toml.read_text()
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace("nav_shape = [5, 7]", "nav_shape = [4, 7]"))
    with pytest.raises(ValueError, match="inconsistent CSR"):
        open_raw_csr(str(bad))
    bad.write_text(text.replace("sig_shape = [24, 20]", "sig_shape = [24]"))
    with pytest.raises(ValueError, match="sig_shape"):
        open_raw_csr(str(bad))
    bad.write_text(text.replace('filetype = "raw_csr"', 'filetype = "hdf5"'))
    with pytest.raises(ValueError, match="filetype"):
        open_raw_csr(str(bad))
    bad.write_text(text.replace("data_dtype", "dtype_of_data"))
    with pytest.raises(ValueError, match="data_file and data_dtype"):
        open_raw_csr(str(bad))


def test_virtual_rows_checks_shapes(tmp_path, vol):
    r = open_raw_csr(str(write_raw_csr(tmp_path, "p", vol)))
    with pytest.raises(ValueError, match="weights"):
        r.virtual_rows(np.zeros((1, 10), np.float32), 0, 1, 0, 1, np.zeros((1, 1, 1), np.float32))
    with pytest.raises(ValueError, match="out"):
        r.virtual_rows(np.zeros((1, 480), np.float32), 0, 2, 0, 1, np.zeros((1, 1, 1), np.float32))


@pytest.mark.parametrize("dtypes", [("<i8", ">u4", ">u2"), ("<i8", "<u4", "<f2"), ("<i8", ">i8", "|b1"),
                                    (">i8", "<u2", ">f8")])
def test_dtypes_numba_cannot_read(tmp_path, vol, dtypes):
    """Big-endian, float16 and bool data load, warm up and give the reference results (converted per block)."""
    ip, ix, dv = dtypes
    v = (vol > 0).astype(np.float32) if dv == "|b1" else vol
    r = open_raw_csr(str(write_raw_csr(tmp_path, "p", v, indptr=ip, indices=ix, data=dv)))
    r.warmup()
    assert not r.can_step                                             # a preview would convert the whole scan
    check_reader(r, v)


def test_unsupported_dtypes(tmp_path, vol):
    toml = write_raw_csr(tmp_path, "p", vol)
    for old, new, msg in (('data_dtype = "<u2"', 'data_dtype = "<c8"', "data_dtype '<c8' is not supported"),
                          ('indices_dtype = "<u4"', 'indices_dtype = "<f4"', "indices_dtype '<f4' is not supported")):
        bad = tmp_path / "bad.toml"
        bad.write_text(toml.read_text().replace(old, new))
        with pytest.raises(ValueError, match=msg):
            open_raw_csr(str(bad))


def test_out_of_range_indices(tmp_path, vol):
    """Indices >= sy*sx: sum_frames names the problem, virtual images skip those events (no out-of-bounds read)."""
    toml = write_raw_csr(tmp_path, "p", vol)
    r = open_raw_csr(str(toml))
    idx = np.fromfile(tmp_path / "p_indices.bin", "<u4")
    f = 2 * 7 + 3                                                    # frame (2, 3)
    idx[r.ptr[f]] = SIG[0] * SIG[1] + 5
    idx.tofile(tmp_path / "p_indices.bin")
    r = open_raw_csr(str(toml))
    assert r.sum_frames(0, 1, 0, 7)[1] == 7                           # other rows are fine
    with pytest.raises(ValueError, match=r"scan row 2 holds detector indices \d+\.\.485, outside the \(24, 20\)"):
        r.sum_frames(2, 3, 0, 7)
    w = np.ones((1, SIG[0] * SIG[1]), np.float32)
    out = np.zeros((1, 5, 7), np.float32)
    r.virtual_rows(w, 0, 5, 0, 7, out)
    ok = vol.reshape(5, 7, -1).sum(-1)
    ok[2, 3] -= vol[2, 3].ravel()[np.flatnonzero(vol[2, 3].ravel())[0]]      # the overwritten event is skipped
    assert np.array_equal(out[0], ok)


def test_kernels_serialised_across_threads(tmp_path, vol):
    """Concurrent virtual_rows calls from several threads (numba workqueue would abort without the lock)."""
    from concurrent.futures import ThreadPoolExecutor
    r = open_raw_csr(str(write_raw_csr(tmp_path, "p", vol)))
    w = np.random.default_rng(3).standard_normal((2, SIG[0] * SIG[1])).astype(np.float32)

    def run(_):
        out = np.zeros((2, 5, 7), np.float32)
        r.virtual_rows(w, 0, 5, 0, 7, out)
        return out
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(run, range(24)))
    assert all(np.array_equal(x, res[0]) for x in res)
