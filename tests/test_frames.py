"""readers/frames.py: dense frames in flat files (byte order, headers between frames, alignment, frame offsets) and
the exactness of the kernels behind them."""
import numpy as np
import pytest

from stemview.core import kernels
from stemview.readers import frames
from stemview.readers.frames import FrameReader, map_frames
from stemview.readers.testing import check_reader

NAV, SIG = (5, 7), (12, 10)


@pytest.fixture(scope="module")
def vol():
    return np.random.default_rng(1).poisson(3, (*NAV, *SIG)).astype(np.uint16)


def write(path, vol, dtype, offset=0, gap=0, tail=True):
    """Flat file: `offset` junk bytes, then the frames with `gap` junk bytes between them (and after the last one)."""
    fr = vol.reshape(-1, *vol.shape[-2:]).astype(dtype)
    path.write_bytes(b"\xff" * offset + (b"\xfe" * gap).join(f.tobytes() for f in fr) + b"\xfe" * (gap if tail else 0))
    return path


def reader(path, dtype, nav=NAV, sig=SIG, offset=0, gap=0, **kw):
    return FrameReader(nav, sig, **map_frames(path, dtype, sig, offset, gap), **kw)


@pytest.mark.parametrize("dtype", ["|u1", "|i1", "<u2", ">u2", "<i2", ">i2", "<u4", ">u4", "<i8", "<f4", ">f4", "<f8",
                                   "<f2", "|b1"])
@pytest.mark.parametrize("offset, gap", [(0, 0), (384, 384), (7, 3)])
def test_layouts(tmp_path, vol, dtype, offset, gap):
    """'<u2' runs before '>u2': a kernel compiled for native data must not be reused for swapped data (numba accepts
    such arrays silently and reads wrong values)."""
    v = (vol > 2) if dtype == "|b1" else vol
    r = reader(write(tmp_path / "f.raw", v, dtype, offset, gap, tail=False), dtype, offset=offset, gap=gap)
    assert r.count == 35
    r.warmup()
    check_reader(r, v.astype(np.float64))


def test_unmapped_blocks_equal_mapped_ones(tmp_path, vol, monkeypatch):
    """Data that is only sliceable (as a chunked HDF5 stack) goes through the same kernels, block by block."""
    class Stack:
        dtype, chunks = vol.dtype, (4, *SIG)
        reads = []

        def __getitem__(self, s):
            self.reads.append((s.start, s.stop))
            return vol.reshape(-1, *SIG)[s]
    r = FrameReader(NAV, SIG, count=35, src=Stack(), block_bytes=9 * 120 * 6)
    assert not r.can_step
    check_reader(r, vol)
    Stack.reads.clear()
    r.sum_frames(0, 5, 0, 7)
    assert Stack.reads == [(0, 8), (8, 16), (16, 24), (24, 32), (32, 35)]        # on chunk edges, each frame once
    monkeypatch.setattr(frames, "MAX_GAP", 0)
    Stack.reads.clear()
    Stack.chunks = None
    assert r.sum_frames(1, 3, 2, 4)[1] == 4 and Stack.reads == [(9, 11), (16, 18)]


def test_skip_flyback_and_missing_frames(tmp_path):
    """Frame of (y, x) = skip + y * (nx + flyback) + x; positions after the last frame are empty."""
    fr = np.random.default_rng(2).poisson(3, (2 + 4 * 6 - 3, *SIG)).astype(np.uint16)
    want = np.zeros((4, 5, *SIG), np.uint16)
    for y in range(4):
        for x in range(5):
            if 2 + 6 * y + x < len(fr):
                want[y, x] = fr[2 + 6 * y + x]
    r = reader(write(tmp_path / "f.raw", fr, "<u2"), "<u2", nav=(4, 5), skip=2, flyback=1)
    out = np.zeros((1, 4, 5), np.float32)
    r.virtual_rows(np.ones((1, 120), np.float32), 0, 4, 0, 5, out)
    assert np.array_equal(out[0], want.sum((2, 3)))
    acc, n = r.sum_frames(0, 4, 0, 5)
    assert n == 18 and np.array_equal(acc.reshape(SIG), want.sum((0, 1)))


@pytest.mark.parametrize("dtype, top", [("<u2", 1 << 12), ("<u2", 1 << 16), (">u2", 1 << 16), ("<u4", 1 << 20)])
def test_integer_counts_are_exact(tmp_path, dtype, top):
    """High counts on a wide detector, also with the ramp weights of a centre of mass: float32 sums would be off."""
    sig = (16, 1024)
    v = np.random.default_rng(3).integers(0, top, (2, 3, *sig))
    r = reader(write(tmp_path / "f.raw", v, dtype), dtype, nav=(2, 3), sig=sig)
    yy, xx = np.mgrid[:16, :1024]
    w = np.stack([np.ones(sig), yy, xx]).astype(np.int64)
    out = np.zeros((3, 2, 3), np.float32)
    r.virtual_rows(w.reshape(3, -1).astype(np.float32), 0, 2, 0, 3, out)
    assert np.array_equal(out, np.einsum("kyx,abyx->kab", w, v).astype(np.float32))
    assert np.array_equal(r.sum_frames(0, 2, 0, 3)[0], v.sum((0, 1)).ravel().astype(np.float64))


def test_uint32_accumulators_do_not_overflow(tmp_path, monkeypatch):
    """More full-scale frames than one accumulator may hold: they are split (here with a lowered limit)."""
    v = np.full((8, 8, 2, 2), 65535, np.uint16)
    r = reader(write(tmp_path / "f.raw", v, "<u2"), "<u2", nav=(8, 8), sig=(2, 2))
    seen = []
    real = kernels.dense_sum
    monkeypatch.setattr(frames, "SUM_FRAMES", 5)
    monkeypatch.setattr(frames, "dense_sum", lambda *a: (seen.append(a[-1].shape), real(*a)))
    assert (r.sum_frames(0, 8, 0, 8)[0] == 64 * 65535).all()
    assert seen and all(rows >= 64 / 5 for rows, _ in seen)
    assert kernels.SUM_FRAMES * 65535 < 1 << 32


def test_nan_in_the_data_is_not_lost(tmp_path):
    v = np.ones((2, 2, 4, 40), np.float32)
    v[1, 0, 2, 17] = np.nan
    r = reader(write(tmp_path / "f.raw", v, "<f4"), "<f4", nav=(2, 2), sig=(4, 40))
    out = np.zeros((1, 2, 2), np.float32)
    r.virtual_rows(np.ones((1, 160), np.float32), 0, 2, 0, 2, out)
    assert np.isnan(out[0, 1, 0]) and np.isfinite(out).sum() == 3
    acc = r.sum_frames(0, 2, 0, 2)[0].reshape(4, 40)
    assert np.isnan(acc[2, 17]) and np.isfinite(acc).sum() == 159


def test_one_frame_never_waits_for_a_running_virtual_image(tmp_path, vol, monkeypatch):
    monkeypatch.setattr(frames, "SERIAL_PIXELS", 10)                    # as if the detector were huge
    r = reader(write(tmp_path / "f.raw", vol, "<u2"), "<u2")
    with kernels.KERNEL_LOCK:
        assert np.array_equal(r.sum_frames(1, 2, 3, 4)[0], vol[1, 3].ravel())
