"""Dense frames in flat files: every format that is "a header, then equal-sized frames" is this reader plus the few
numbers that describe its layout.

`FrameReader` reads
- mapped data (`map_frames`): the kernels run directly on the memory-mapped file. An uncompressed scan costs what
  the disk or the page cache delivers;
- anything else that can be sliced into (n, sy, sx) blocks (chunked HDF5 stacks, dtypes numba cannot read): block by
  block through the same kernels.
"""
from __future__ import annotations

from pathlib import Path

import numba
import numpy as np

from ..core.kernels import (KERNEL_LOCK, SUM_FRAMES, dense_max, dense_sum, dense_sum_serial, dense_virtual, scan_frames,
                            spans)

__all__ = ["FrameReader", "map_frames"]

SERIAL_PIXELS = 1 << 22             # sums up to this size run in the calling thread, without waiting for the lock
BLOCK_BYTES = 256 << 20             # memory budget per block of data that cannot be mapped
MAX_GAP = 16                        # read over gaps of up to this many frames instead of splitting the read


def _swap_flag(dt: np.dtype) -> int | None:
    """0: the kernels read `dt` as it is; 2 / 4: as swapped uint16 / uint32; None: it has to be converted."""
    if dt.kind == "b" or dt.kind in "iuf" and dt.isnative and dt.itemsize <= 8 and not (dt.kind == "f" and dt.itemsize < 4):
        return 0
    return dt.itemsize if dt.kind == "u" and dt.itemsize in (2, 4) else None


def _native(a) -> np.ndarray:
    """A C-contiguous copy (or `a` itself) in a dtype the kernels read."""
    a = np.asarray(a)
    dt = np.dtype(np.float32) if a.dtype.kind == "f" and a.dtype.itemsize < 4 else \
        np.dtype(np.uint8) if a.dtype.kind == "b" else np.dtype(np.float64) if a.dtype.itemsize > 8 else \
        a.dtype.newbyteorder("=")
    return np.ascontiguousarray(a, dt)


def map_frames(path, dtype, sig, offset=0, gap=0) -> dict:
    """FrameReader arguments for a file of `sig`-shaped frames: the first starts at byte `offset`, `gap` bytes lie
    between two frames."""
    dt, size = np.dtype(dtype), Path(path).stat().st_size
    if dt.kind not in "biuf":
        raise ValueError(f"{path}: dtype {dt} is not supported; only real numeric data is")
    n_sig = int(sig[0]) * int(sig[1])
    stride = n_sig * dt.itemsize + gap
    count = max(0, (size - offset + gap) // stride)
    swap = _swap_flag(dt)
    raw = np.memmap(path, np.uint8, "r") if count else np.zeros(0, np.uint8)
    if swap is not None and gap % dt.itemsize == 0 and count:
        shift = offset % dt.itemsize                                # HDF5 may start data at any byte
        mapped = np.dtype(np.uint8) if dt.kind == "b" else dt.newbyteorder("=")
        return dict(count=count, buf=np.frombuffer(raw, mapped, (size - shift) // dt.itemsize, shift), swap=swap,
                    first=(offset - shift) // dt.itemsize, stride=stride // dt.itemsize)
    sy, sx = (int(v) for v in sig)
    return dict(count=count, src=np.ndarray((count, sy, sx), dt, raw, offset if count else 0,
                                            (stride, sx * dt.itemsize, dt.itemsize)))


class FrameReader:
    """`count` frames of shape `sig`, scanned row by row; implements :class:`stemview.readers.Reader`.

    Scan position (y, x) is frame ``skip + y * (nx + flyback) + x``; positions beyond the last frame are empty.
    Either `buf` (flat mapped array, with `first`, `stride`, `swap` as in core/kernels.py) or `src` (sliced into
    blocks of frames; a `chunks` attribute aligns the blocks).
    """

    sparse = False

    def __init__(self, nav, sig, *, count, buf=None, first=0, stride=0, swap=0, src=None, skip=0, flyback=0,
                 block_bytes=BLOCK_BYTES, files=()):
        self.nav_shape, self.sig_shape = (int(nav[0]), int(nav[1])), (int(sig[0]), int(sig[1]))
        self.n_sig = self.sig_shape[0] * self.sig_shape[1]
        self.count, self.skip, self.flyback = int(count), int(skip), int(flyback)
        self.buf, self.first, self.stride, self.swap, self.src = buf, int(first), int(stride), int(swap), src
        self.block_bytes = int(block_bytes)
        self.files = [str(f) for f in files]
        self.dtype = buf.dtype if buf is not None else src.dtype
        self.nbytes = self.nav_shape[0] * self.nav_shape[1] * self.n_sig * self.dtype.itemsize
        self.can_step = buf is not None

    def _frames(self, y0, y1, x0, x1, step=1):
        f = scan_frames(self.nav_shape, y0, y1, x0, x1, step, self.skip, self.nav_shape[1] + self.flyback)
        f[f >= self.count] = -1
        return f

    def _blocks(self, frames):
        """(slice into `frames`, buffer, first, stride, swap) covering the ascending frame numbers `frames`."""
        if self.buf is not None:
            yield slice(None), self.buf, self.first, self.stride, self.swap
            return
        chunk = (getattr(self.src, "chunks", None) or (1,))[0]
        m = max(1, self.block_bytes // (self.n_sig * (self.dtype.itemsize + 4)) // chunk) * chunk
        cuts = np.flatnonzero(np.diff(frames) > max(MAX_GAP, chunk)) + 1
        for a, b in zip([0, *cuts], [*cuts, len(frames)]):
            while a < b:
                lo = int(frames[a])
                e = a + int(np.searchsorted(frames[a:b], lo // chunk * chunk + m))
                yield slice(a, e), _native(self.src[lo:int(frames[e - 1]) + 1]).ravel(), -lo * self.n_sig, self.n_sig, 0
                a = e

    def sum_frames(self, y0, y1, x0, x1):
        return self._sum(self._frames(y0, y1, x0, x1).ravel())

    def combine_frames(self, pick, y0, x0, op="sum"):
        f = self._frames(y0, y0 + pick.shape[0], x0, x0 + pick.shape[1])[pick]
        if op == "sum":
            return self._sum(f)
        f = f[f >= 0]
        if not len(f):
            return np.zeros(self.n_sig), 0
        top = np.full(self.n_sig, -np.inf)
        for part, buf, first, stride, swap in self._blocks(f):
            acc = np.full((min(numba.get_num_threads(), len(f[part])), self.n_sig), -np.inf)
            with KERNEL_LOCK:
                dense_max(buf, first, stride, f[part], swap, acc)
            np.maximum(top, acc.max(0), out=top)
        return np.where(top == -np.inf, np.nan, top), len(f)             # (NaN in every frame)

    def _sum(self, f):
        f = f[f >= 0]
        total = np.zeros(self.n_sig, np.float64)
        if not len(f):
            return total, 0
        for part, buf, first, stride, swap in self._blocks(f):
            fr = f[part]
            small = buf.dtype.kind == "u" and buf.dtype.itemsize <= 2
            serial = len(fr) == 1 or (len(fr) * self.n_sig <= SERIAL_PIXELS and len(fr) <= SUM_FRAMES)
            rows = 1 if serial else max(-(-len(fr) // SUM_FRAMES), min(numba.get_num_threads(), len(fr)))
            acc = np.zeros((rows, self.n_sig), np.uint32 if small else np.float64)
            if serial:
                dense_sum_serial(buf, first, stride, fr, swap, acc[0])
            else:
                with KERNEL_LOCK:
                    dense_sum(buf, first, stride, fr, swap, acc)
            total += acc.sum(0, dtype=np.float64)
        return total, len(f)

    def virtual_rows(self, weights, y0, y1, x0, x1, out, step=1):
        w = np.ascontiguousarray(weights, np.float32)
        if w.ndim != 2 or w.shape[1] != self.n_sig:
            raise ValueError(f"weights shape {weights.shape}, expected (K, {self.n_sig})")
        w = w.reshape(-1, *self.sig_shape)
        lo, hi = spans(w)
        frames = self._frames(y0, y1, x0, x1, step).ravel()
        at = np.flatnonzero(frames >= 0)
        if not len(at):
            return
        frames, res = frames[at], np.zeros((len(w), len(frames)), np.float32)
        for part, buf, first, stride, swap in self._blocks(frames):
            vals = np.empty((len(w), len(frames[part])), np.float32)
            with KERNEL_LOCK:
                dense_virtual(buf, first, stride, frames[part], w, lo, hi, swap, vals)
            res[:, at[part]] = vals
        out += res.reshape(out.shape)

    def warmup(self):
        """Compile the kernels for this data's type on one tiny frame (not the data)."""
        if self.buf is not None:                                        # as the mapping: read-only, maybe unaligned
            buf = np.frombuffer(bytes(17), self.buf.dtype, 1, 0 if self.buf.flags.aligned else 1)
        else:
            buf = np.zeros(1, _native(np.zeros(0, self.dtype)).dtype)
        f, one = np.zeros(1, np.int64), np.ones((1, 1, 1), np.float32)
        lo, hi = spans(one)
        acc = np.zeros((1, 1), np.uint32 if buf.dtype.kind == "u" and buf.dtype.itemsize <= 2 else np.float64)
        dense_sum_serial(buf, 0, 1, f, self.swap, acc[0])
        with KERNEL_LOCK:
            dense_sum(buf, 0, 1, f, self.swap, acc)
            dense_virtual(buf, 0, 1, f, one, lo, hi, self.swap, np.zeros((1, 1), np.float32))
