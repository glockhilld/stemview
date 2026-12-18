"""stemview.core: Calibration, Correction, Stack (any detector size), VirtualCache."""
import os
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from m1_helpers import random_volume, shift_image, write_raw_csr
from stemview.core import (Calibration, Correction, Stack, VirtualCache, electron_wavelength_pm, inv_nm_to_mrad,
                           mrad_to_inv_nm)
from stemview.core.cache import default_cache_dir
from stemview.readers.raw_csr import open_raw_csr
from stemview.readers.testing import ArrayReader


# --------------------------------------------------------------------------- calibration
@pytest.mark.parametrize("kv,pm", [(200, 2.5079), (300, 1.9687), (100, 3.7014), (80, 4.1757), (20, 8.5885)])
def test_electron_wavelength(kv, pm):
    assert electron_wavelength_pm(kv) == pytest.approx(pm, abs=1e-4)


def test_unit_conversion():
    assert mrad_to_inv_nm(1.0, 200) == pytest.approx(1 / 2.50793, rel=1e-5)        # 0.3987 1/nm per mrad
    assert inv_nm_to_mrad(mrad_to_inv_nm(3.7, 300), 300) == pytest.approx(3.7, rel=1e-12)
    with pytest.raises(ValueError):
        electron_wavelength_pm(0)


def test_calibration():
    c = Calibration((255.5, 256), k_per_px=0.44)
    assert c.centre == (255.5, 256.0) and c.k_unit == "mrad"
    assert c.mrad_per_px == 0.44 and c.inv_nm_per_px == 0.0                       # no voltage: no conversion
    c = Calibration((1, 2), k_per_px=0.02, k_unit="1/nm", ht_kv=200)
    assert c.mrad_per_px == pytest.approx(0.02 * 2.50793, rel=1e-5) and c.inv_nm_per_px == 0.02
    assert Calibration((1, 2)).mrad_per_px == 0.0
    with pytest.raises(ValueError, match="k_unit"):
        Calibration((1, 2), k_unit="A")


# --------------------------------------------------------------------------- correction
SIG = (16, 12)
N_SIG = SIG[0] * SIG[1]


def _mask_and_W(rng, sig=SIG, order=None):
    """Random mask; W = mean of the unmasked 4-neighbours (dyadic weights 1, 1/2, 1/4 where possible)."""
    sy, sx = sig
    mask = np.zeros(sig, bool)
    mask[rng.integers(1, sy - 1, 8), rng.integers(1, sx - 1, 8)] = True
    mask[0, 3] = mask[sy - 1, sx - 1] = True
    idx = np.flatnonzero(mask.ravel()) if order is None else order(np.flatnonzero(mask.ravel()))
    rows, cols, vals = [], [], []
    for i, f in enumerate(idx):
        y, x = divmod(int(f), sx)
        nb = [(y + dy) * sx + x + dx for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0))
              if 0 <= y + dy < sy and 0 <= x + dx < sx and not mask[y + dy, x + dx]]
        nb = nb[:2] if len(nb) == 3 else nb
        rows += [i] * len(nb); cols += nb; vals += [1 / len(nb)] * len(nb)
    W = sp.csr_matrix((vals, (rows, cols)), shape=(len(idx), N_SIG), dtype=np.float32)
    stop = np.zeros(sig, bool); stop[6:9, 5:8] = True
    return Correction(sig, mask, stop, idx, W)


def test_correction_identity_and_codes():
    rng = np.random.default_rng(0)
    corr = _mask_and_W(rng, order=rng.permutation)
    dense = rng.integers(0, 9, N_SIG).astype(np.float64)
    m = (rng.integers(-8, 9, (3, N_SIG)) / 8)
    eff = corr.effective_weights(m)
    assert eff.shape == (3, N_SIG) and eff.dtype == np.float64 and not eff[:, corr.mask_idx].any()
    assert np.array_equal(eff @ dense, m @ corr.inpaint(dense.copy()))          # m_eff . raw == m . inpainted
    for k in range(3):
        assert np.array_equal(corr.effective_weights(m[k])[0], eff[k])
    off = corr.effective_weights(m, inpaint=False)
    assert np.array_equal(off, np.where(corr.mask.ravel(), 0, m))
    codes = corr.codes()
    assert set(np.unique(codes)) == {0, 1, 2} and (codes[corr.stop] == 2).all()
    ident = Correction.identity(SIG)
    assert np.array_equal(ident.inpaint(dense.copy()), dense) and np.array_equal(ident.effective_weights(m), m)


def test_correction_validation():
    with pytest.raises(ValueError, match="mask has shape"):
        Correction(SIG, mask=np.zeros((4, 4)))
    with pytest.raises(ValueError, match="W has shape"):
        Correction(SIG, mask=np.eye(*SIG), W=sp.csr_matrix((3, N_SIG)))
    with pytest.raises(ValueError, match="flat pixel indices"):
        Correction(SIG, mask_idx=[N_SIG])
    mask = np.zeros(SIG, bool); mask.flat[[5, 9, 30]] = True
    assert np.array_equal(Correction(SIG, mask, mask_idx=[30, 5, 9]).mask_idx, [30, 5, 9])
    with pytest.raises(ValueError, match=r"mask_idx \(3 pixels\) and mask \(3 pixels\) do not list the same"):
        Correction(SIG, mask, mask_idx=[30, 5, 10])                   # W rows would land on the wrong pixels
    with pytest.raises(ValueError, match="do not list the same"):
        Correction(SIG, mask, mask_idx=[30, 5])
    with pytest.raises(ValueError, match="more than once"):
        Correction(SIG, mask, mask_idx=[30, 5, 9, 5])
    with pytest.raises(ValueError, match=r"W has shape \(2, 192\), expected \(3, 192\)"):
        Correction(SIG, mask, mask_idx=[30, 5, 9], W=sp.csr_matrix((2, N_SIG)))
    only_idx = Correction(SIG, mask_idx=[9, 5])                       # no mask given: it follows mask_idx
    assert np.array_equal(np.flatnonzero(only_idx.mask), [5, 9])


# --------------------------------------------------------------------------- stack
@pytest.fixture(scope="module")
def poses():
    rng = np.random.default_rng(3)
    return [random_volume(rng, (6, 7), SIG, per_frame=50, empty=[(1, 1)]),
            random_volume(rng, (5, 8), SIG, per_frame=50)]


SHIFTS, OFFSETS, GRID = [[0, 0], [1, -2]], [[0, 0], [2, -1]], (1, 6, 0, 7)


def _ref_frame(vols, corr, gy, gx, inpaint=True):
    """Aligned, corrected sum of all poses at grid (gy, gx) (dense reference)."""
    out = np.zeros(SIG)
    for k, v in enumerate(vols):
        y, x = gy + GRID[0] - SHIFTS[k][0], gx + GRID[2] - SHIFTS[k][1]
        if 0 <= y < v.shape[0] and 0 <= x < v.shape[1]:
            f = v[y, x].astype(np.float64).ravel()
            f = corr.inpaint(f) if inpaint else f
            out += shift_image(f.reshape(SIG), OFFSETS[k])
    return out


@pytest.mark.parametrize("kind", ["array", "raw_csr"])
def test_stack_dp_and_virtual(tmp_path, poses, kind):
    rng = np.random.default_rng(4)
    corr = _mask_and_W(rng, order=rng.permutation)
    readers = ([ArrayReader(v) for v in poses] if kind == "array" else
               [open_raw_csr(str(write_raw_csr(tmp_path, f"p{k}", v, short=k == 1))) for k, v in enumerate(poses)])
    st = Stack(readers, SHIFTS, OFFSETS, GRID, corr)
    assert st.shape == (5, 7) and st.sig_shape == SIG and st.n_poses == 2
    for inpaint in (True, False):
        for gy in range(5):
            for gx in range(7):
                dp, n = st.dp(gy, gy + 1, gx, gx + 1, inpaint=inpaint)
                assert dp.dtype == np.float32 and dp.shape == SIG
                assert np.array_equal(dp, _ref_frame(poses, corr, gy, gx, inpaint).astype(np.float32))
    roi, n = st.dp(0, 5, 2, 6)
    assert n == sum(1 for gy in range(5) for gx in range(2, 6) for k in range(2)
                    if 0 <= gy + 1 - SHIFTS[k][0] < poses[k].shape[0] and 0 <= gx - SHIFTS[k][1] < poses[k].shape[1])
    assert np.array_equal(roi, sum(_ref_frame(poses, corr, gy, gx) for gy in range(5) for gx in range(2, 6)))
    # virtual image == virtual detector applied to the frames dp() shows (dyadic weights: exact)
    m = (rng.integers(-8, 9, (3, N_SIG)) / 8).astype(np.float32)
    img = st.virtual(m, inpaint=True, block=2)
    assert img.shape == (3, 5, 7) and img.dtype == np.float32
    ref = np.array([[[(_ref_frame(poses, corr, gy, gx).ravel() * m[k]).sum() for gx in range(7)] for gy in range(5)]
                    for k in range(3)])
    assert np.array_equal(img, ref.astype(np.float32))
    for k in range(3):                                                     # K detectors == K single passes
        assert np.array_equal(st.virtual(m[k])[0], img[k])


def test_stack_progress_cancel(poses):
    st = Stack([ArrayReader(v) for v in poses], SHIFTS, OFFSETS, GRID)
    done = []
    st.virtual(np.ones(N_SIG, np.float32), progress=lambda im, d: done.append((im.shape, d)), block=2)
    assert done == [((1, 5, 7), 2), ((1, 5, 7), 4), ((1, 5, 7), 5)]
    assert st.virtual(np.ones(N_SIG), cancel=lambda: True) is None


def test_stack_validation(poses):
    a, b = ArrayReader(poses[0]), ArrayReader(np.zeros((2, 2, 8, 8)))
    with pytest.raises(ValueError, match="detector shape"):
        Stack([a, b])
    with pytest.raises(ValueError, match="scan_shifts"):
        Stack([a], scan_shifts=[[0, 0], [1, 1]])
    with pytest.raises(ValueError, match="grid"):
        Stack([a], grid=[0, 0, 0, 3])
    with pytest.raises(ValueError, match="correction"):
        Stack([a], correction=Correction.identity((3, 3)))
    with pytest.raises(ValueError, match=r"scan_shifts must be whole numbers .*\[\[0\.0, 0\.0\], \[1\.5, 2\.0\]\]"):
        Stack([a, a], scan_shifts=np.array([[0, 0], [1.5, 2]]))            # e.g. read from an .npz: not truncated
    with pytest.raises(ValueError, match="dp_offsets must be whole numbers"):
        Stack([a], dp_offsets=np.array([[np.nan, 0]]))
    with pytest.raises(ValueError, match="grid must be whole numbers"):
        Stack([a], grid=[0, 2.5, 0, 3])
    st = Stack([a, a], scan_shifts=np.array([[0.0, 0.0], [1.0, -2.0]]))    # integral floats are fine
    assert st.scan_shifts.dtype.kind == "i" and st.scan_shifts.tolist() == [[0, 0], [1, -2]]
    st = Stack([a], dp_offsets=[[40, 0]])                                  # offset beyond the detector
    assert not st.dp(0, 1, 0, 1)[0].any()


# --------------------------------------------------------------------------- cache
def test_cache_roundtrip_and_lru(tmp_path):
    c = VirtualCache(tmp_path / "c", max_bytes=3 * 400 + 3 * 128)
    imgs = {f"k{i}": np.full((10, 10), i, np.float32) for i in range(4)}
    assert c.get("k0") is None
    for i, (k, a) in enumerate(imgs.items()):
        c.put(k, a)
        os.utime(c._path(k), ns=(10**18 + i, 10**18 + i))                 # deterministic ages
        if i == 2:
            assert np.array_equal(c.get("k0"), imgs["k0"])                 # touch k0 -> most recent
    assert c.get("k1") is None                                             # LRU entry evicted, k0 survived
    assert all(np.array_equal(c.get(k), imgs[k]) for k in ("k0", "k2", "k3"))
    c._path("k2").write_bytes(b"garbage")
    assert c.get("k2") is None and not c._path("k2").exists()
    c.put("big", np.zeros(10_000, np.float32))                             # larger than the cap: not stored
    assert c.get("big") is None


def test_cache_dir_default(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert default_cache_dir() == tmp_path / "stemview"
    assert VirtualCache().root == tmp_path / "stemview" / "virtual"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert default_cache_dir() == Path.home() / ".cache" / "stemview"


def test_cache_never_raises(tmp_path, monkeypatch, caplog):
    c = VirtualCache(tmp_path / "c")
    c.root.mkdir()
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    c._path("empty").write_bytes(b"")                                       # zero-length .npy -> EOFError
    assert c.get("empty") is None and not c._path("empty").exists()
    c.put("locked", a)
    os.chmod(c._path("locked"), 0)                                          # unreadable entry
    real_unlink = Path.unlink

    def no_unlink(self, missing_ok=False):
        raise PermissionError(13, "Permission denied", str(self))
    monkeypatch.setattr(Path, "unlink", no_unlink)                          # ... that cannot be deleted either
    try:
        assert c.get("locked") is None
    finally:
        monkeypatch.setattr(Path, "unlink", real_unlink)
        os.chmod(c._path("locked"), 0o600)
    assert "cannot delete" in caplog.text
    monkeypatch.setattr(np, "load", lambda *a, **k: (_ for _ in ()).throw(EOFError("boom")))
    assert c.get("locked") is None                                          # any load error: drop, recompute
    monkeypatch.undo()
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError(28, "No space left")))
    c.put("full", a)                                                        # no exception ...
    monkeypatch.undo()
    assert c.get("full") is None and not list(c.root.glob("*.tmp"))         # ... and no temporary file left


def test_cache_evict_removes_stale_tmp(tmp_path):
    c = VirtualCache(tmp_path)
    old, fresh = tmp_path / "a.tmp", tmp_path / "b.tmp"
    old.write_bytes(b"x"); fresh.write_bytes(b"y")
    os.utime(old, (1, 1))
    c.put("k", np.zeros(3, np.float32))
    assert not old.exists() and fresh.exists() and c.get("k") is not None
