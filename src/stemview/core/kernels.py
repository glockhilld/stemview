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


def scan_frames(nav, y0, y1, x0, x1, step=1) -> np.ndarray:
    """Frame numbers y * nx + x of every `step`-th row and column of [y0, y1) x [x0, x1); -1 outside the scan."""
    ny, nx = nav
    ys, xs = np.arange(y0, y1, step), np.arange(x0, x1, step)
    f = (ys[:, None] * nx + xs).astype(np.int64, copy=False)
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
