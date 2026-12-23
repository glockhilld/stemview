"""The Reader interface.

A Reader gives access to ONE acquisition: a 2D scan (``nav_shape``) of 2D detector frames (``sig_shape``).
Everything format-independent - multi-pose alignment (Stack), mask / inpainting (Correction), calibration -
is built on top of these two methods, so a new file format only has to implement them.

Conventions
- Frames are flattened in C order: detector pixel (py, px) is index ``py * sig_shape[1] + px``;
  ``n_sig = sig_shape[0] * sig_shape[1]``.
- Scan rectangles are half-open, ``[y0, y1) x [x0, x1)``, in this acquisition's own scan coordinates. Bounds may
  lie partly or wholly outside ``nav_shape`` (an aligned multi-pose stack asks for shifted rectangles); scan
  positions outside the scan are skipped, never an error.
- Values are counts (any real dtype on disk); results are float64 (sums) or float32 (virtual images).

Optional extras (not part of the protocol, used when present): ``files`` - the paths the data lives in, for the
virtual-image cache fingerprint (default: the file part of the location); ``warmup()`` - compile / prepare
whatever the first virtual image would otherwise wait for, without reading the data; ``can_step = True`` -
``virtual_rows`` takes ``step=s`` and computes only every s-th row and column of the rectangle (``out`` has shape
``(K, ceil((y1-y0)/s), ceil((x1-x0)/s))``), s**2 times faster than the whole: live previews need it; ``nbytes`` -
size of the (uncompressed) data, decides whether the first look sums every frame or a sample;
``combine_frames(pick, y0, x0, op)`` - like ``sum_frames`` for the positions marked in ``pick`` (bool (h, w), its corner
at scan position (y0, x0)), ``op`` "sum" or "max" (pixel by pixel, of single frames); without it `combine_frames` below
goes through ``sum_frames``; ``metadata`` - dict of
facts about the file (JSON-ready); its ``calib`` entry (``k_per_px`` + ``k_unit``, ``scan_step`` + ``scan_unit``,
``ht_kv``) is used where the dataset config says nothing.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Reader(Protocol):
    nav_shape: tuple[int, int]     # (scan rows, scan cols)
    sig_shape: tuple[int, int]     # (detector rows, detector cols)
    sparse: bool                   # True: frames stored sparsely (single-frame reads are cheap)

    def sum_frames(self, y0: int, y1: int, x0: int, x1: int) -> tuple[np.ndarray, int]:
        """Sum of the frames at scan positions [y0, y1) x [x0, x1) that lie inside the scan.

        Returns ``(acc, n)``: ``acc`` float64 of shape ``(n_sig,)``, ``n`` the number of frames summed.
        An empty intersection returns zeros and 0.
        """
        ...

    def virtual_rows(self, weights: np.ndarray, y0: int, y1: int, x0: int, x1: int, out: np.ndarray) -> None:
        """K virtual detectors at once over a scan rectangle, accumulated into ``out``.

        ``weights``: float32, C-contiguous, shape ``(K, n_sig)``. ``out``: float32, shape ``(K, y1-y0, x1-x0)``.
        For every scan position (y, x) inside both the rectangle and the scan:
            ``out[k, y-y0, x-x0] += sum_p weights[k, p] * frame(y, x)[p]``
        Entries for positions outside the scan are left unchanged. Callers pass small row blocks so they can
        stream progress and cancel between calls; the heavy loop should release the GIL (numba ``nogil=True``
        or numpy) so that DP requests are served meanwhile.

        Threads: callers must not run ``virtual_rows`` of numba-parallel readers from several threads at once -
        numba's default (workqueue) threading layer aborts the process on concurrent parallel launches. stemview
        computes virtual images in a single worker thread, pose after pose (and the raw_csr reader serialises
        its kernels with a lock as well). ``sum_frames`` may be called from several threads.
        """
        ...


def runs(pick) -> np.ndarray:
    """(n, 3) row, first column, end column of the runs of True in a 2D bool array, row by row."""
    p = np.zeros((pick.shape[0], pick.shape[1] + 2), np.int8)
    p[:, 1:-1] = pick
    d = np.diff(p, axis=1)
    (y, a), (_, b) = np.nonzero(d == 1), np.nonzero(d == -1)
    return np.stack([y, a, b], 1)


def combine_frames(reader, pick, y0, x0, op="sum") -> tuple[np.ndarray, int]:
    """``reader.combine_frames(pick, y0, x0, op)``, or the same from ``sum_frames``: ``(acc, n)``, zeros without frames."""
    if op not in ("sum", "max"):
        raise ValueError(f"op must be sum or max, got {op!r}")
    if callable(getattr(reader, "combine_frames", None)):
        return reader.combine_frames(pick, y0, x0, op)
    acc, n = None, 0
    for y, a, b in runs(pick):
        for s, e in ([(a, b)] if op == "sum" else [(x, x + 1) for x in range(a, b)]):
            v, m = reader.sum_frames(y0 + int(y), y0 + int(y) + 1, x0 + int(s), x0 + int(e))
            if m:
                acc, n = (v if acc is None else acc + v if op == "sum" else np.fmax(acc, v)), n + m
    return (np.zeros(reader.sig_shape[0] * reader.sig_shape[1]) if acc is None else acc), n
