"""The numba kernels behind virtual images, and the lock they need.

Kernels do not know the scan: they get an array of *frame numbers* (int64, -1 = no such frame) and return one value
per entry, so a rectangle, a coarse grid or a scan with flyback frames is just another array (see `scan_frames`).
They run in parallel over the frames. numba's default (workqueue) threading layer aborts the process when parallel
kernels are launched from several threads at once: call them with KERNEL_LOCK held.
"""
from __future__ import annotations

import threading

import numba
import numpy as np

KERNEL_LOCK = threading.Lock()


def scan_frames(nav, y0, y1, x0, x1, step=1, first=0, line=None) -> np.ndarray:
    """Frame numbers first + y * line + x (line: frames per scan row, default nx) of every `step`-th row and column
    of [y0, y1) x [x0, x1); -1 outside the scan."""
    ny, nx = nav
    ys, xs = np.arange(y0, y1, step), np.arange(x0, x1, step)
    f = (first + ys[:, None] * (line or nx) + xs).astype(np.int64, copy=False)
    if y0 < 0 or y1 > ny:
        f[(ys < 0) | (ys >= ny)] = -1
    if x0 < 0 or x1 > nx:
        f[:, (xs < 0) | (xs >= nx)] = -1
    return f


@numba.njit(parallel=True, nogil=True, cache=True)
def csr_virtual_1(ptr, idx, val, base, n_sig, frames, w, out):
    """out[i] = sum_q w[idx[q]] * val[q] over the events q of frame frames[i]; idx / val hold the events from number
    `base` on. Accumulated in float64, in event order. Events with an index outside [0, n_sig) are skipped."""
    for i in numba.prange(len(frames)):
        f = frames[i]
        acc = 0.0
        if f >= 0:
            for q in range(ptr[f] - base, ptr[f + 1] - base):
                p = idx[q]
                if p < 0 or p >= n_sig:
                    continue
                acc += w[p] * val[q]
        out[i] = acc


@numba.njit(parallel=True, nogil=True, cache=True)
def csr_virtual_k(ptr, idx, val, base, n_sig, frames, wt, out):
    """K detectors at once, wt = weights.T (n_sig, K): a pixel's K weights are adjacent. out (K, len(frames));
    same arithmetic per detector as csr_virtual_1 (which is ~4x faster for K = 1: scalar accumulator)."""
    K = wt.shape[1]
    for i in numba.prange(len(frames)):
        f = frames[i]
        acc = np.zeros(K, np.float64)
        if f >= 0:
            for q in range(ptr[f] - base, ptr[f + 1] - base):
                p = idx[q]
                if p < 0 or p >= n_sig:
                    continue
                v = val[q]
                for k in range(K):
                    acc[k] += wt[p, k] * v
        for k in range(K):
            out[k, i] = acc[k]


# --------------------------------------------------------------------------- dense frames
# Frame f is n_sig consecutive values of the flat array `buf` from first + f * stride on (stride > n_sig: a header or
# footer between frames). Slicing rows out of the flat array keeps them contiguous for the compiler; a strided 4D view
# of the same bytes is ~8x slower. `swap` = 2 or 4: `buf` holds uint16 / uint32 in the other byte order (numba does
# not reliably reject such arrays, so callers pass a native view and this flag). Everything is accumulated in
# float64, which is exact for integer counts. No "nnan" fast-math: NaN in the data must come out as NaN.
_FAST = {"reassoc", "contract"}


@numba.njit(nogil=True, cache=True)
def _swapped(v, swap):
    v = np.uint32(v)
    if swap == 2:
        return np.uint32(((v >> 8) | (v << 8)) & 0xffff)
    return np.uint32((v >> 24) | ((v >> 8) & 0xff00) | ((v << 8) & 0xff0000) | ((v & 0xff) << 24))


@numba.njit(nogil=True, cache=True, fastmath=_FAST)
def _dot(w, v):
    acc = 0.0
    for x in range(len(w)):
        acc += np.float64(w[x]) * np.float64(v[x])
    return acc


@numba.njit(nogil=True, cache=True, fastmath=_FAST)
def _dot_swapped(w, v, swap):
    acc = 0.0
    for x in range(len(w)):
        acc += np.float64(w[x]) * np.float64(_swapped(v[x], swap))
    return acc


@numba.njit(nogil=True, cache=True)
def _dot_used(w, v):
    """_dot over the non-zero weights only (slow): a broken pixel that is NaN in the data, but has no weight."""
    acc = 0.0
    for x in range(len(w)):
        if w[x] != 0:
            acc += np.float64(w[x]) * np.float64(v[x])
    return acc


@numba.njit(nogil=True, cache=True)
def _add(acc, v):
    for x in range(len(acc)):
        acc[x] += v[x]


@numba.njit(nogil=True, cache=True)
def _add_swapped(acc, v, swap):
    for x in range(len(acc)):
        acc[x] += _swapped(v[x], swap)


def spans(w):
    """Per detector (K, sy, sx) and detector row the column range [lo, hi) that holds its non-zero weights."""
    nz = w != 0
    some = nz.any(2)
    return np.where(some, nz.argmax(2), 0), np.where(some, w.shape[2] - nz[:, :, ::-1].argmax(2), 0)


@numba.njit(parallel=True, nogil=True, cache=True)
def dense_virtual(buf, first, stride, frames, w, lo, hi, swap, out):
    """out[k, i] = sum of w[k] * frame frames[i], reading only the columns [lo, hi) of every detector row."""
    K, sy, sx = w.shape
    for i in numba.prange(len(frames)):
        f = frames[i]
        for k in range(K):
            acc = 0.0
            if f >= 0:
                for y in range(sy):
                    a, b = lo[k, y], hi[k, y]
                    if b > a:
                        o = first + f * stride + y * sx
                        s = _dot_swapped(w[k, y, a:b], buf[o + a:o + b], swap) if swap else \
                            _dot(w[k, y, a:b], buf[o + a:o + b])
                        acc += s if s == s else _dot_used(w[k, y, a:b], buf[o + a:o + b])
            out[k, i] = acc


SUM_FRAMES = 1 << 16                    # uint8 / uint16 frames that a uint32 accumulator can hold


@numba.njit(nogil=True, cache=True)
def dense_sum_serial(buf, first, stride, frames, swap, acc):
    """Adds the frames to acc (n_sig,): uint32 (up to SUM_FRAMES uint8 / uint16 frames) or float64. May run in any
    thread, without the lock."""
    for f in frames:
        o = first + f * stride
        if swap:
            _add_swapped(acc, buf[o:o + len(acc)], swap)
        else:
            _add(acc, buf[o:o + len(acc)])


@numba.njit(parallel=True, nogil=True, cache=True)
def dense_sum(buf, first, stride, frames, swap, acc):
    """Adds the frames to the rows of `acc` (T, n_sig), an equal share to each: one parallel task per row."""
    n, nt = len(frames), len(acc)
    for t in numba.prange(nt):
        dense_sum_serial(buf, first, stride, frames[t * n // nt:(t + 1) * n // nt], swap, acc[t])


# --------------------------------------------------------------------------- maximum over frames
@numba.njit(parallel=True, nogil=True, cache=True)
def dense_max(buf, first, stride, frames, swap, acc):
    """Raises the rows of `acc` (T, n_sig), float64, to the values of an equal share of the frames each; NaN never wins."""
    n, nt = len(frames), len(acc)
    for t in numba.prange(nt):
        top = acc[t]
        for i in range(t * n // nt, (t + 1) * n // nt):
            o = first + frames[i] * stride
            for p in range(len(top)):
                v = np.float64(_swapped(buf[o + p], swap)) if swap else np.float64(buf[o + p])
                if v > top[p]:
                    top[p] = v


@numba.njit(parallel=True, nogil=True, cache=True)
def csr_combine(ptr, idx, val, base, n_sig, frames, largest, acc):
    """Adds the frames to the rows of `acc` (T, n_sig), float64, or (`largest`) raises them to the frames' values; a pixel
    may be listed several times in a frame, and is 0 where it is not listed (so a maximum is at least 0). Returns the
    number of events outside [0, n_sig), which are skipped."""
    n, nt, outside = len(frames), len(acc), 0
    for t in numba.prange(nt):
        out, one = acc[t], np.zeros(n_sig if largest else 0, np.float64)
        for i in range(t * n // nt, (t + 1) * n // nt):
            a, b = ptr[frames[i]] - base, ptr[frames[i] + 1] - base
            for q in range(a, b):
                p = idx[q]
                if 0 <= p < n_sig:
                    if largest:
                        one[p] += val[q]
                    else:
                        out[p] += val[q]
                else:
                    outside += 1
            if largest:
                for q in range(a, b):
                    p = idx[q]
                    if 0 <= p < n_sig:
                        if one[p] > out[p]:
                            out[p] = one[p]
                        one[p] = 0
    return outside
