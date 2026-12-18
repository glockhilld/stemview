"""raw_csr reader: LiberTEM-style sparse 4D-STEM data (CSR row pointer + flat detector indices + counts).

The descriptor is a TOML file; data file paths in it are relative to the descriptor's directory:

    [params]
    filetype = "raw_csr"
    nav_shape = [ny, nx]            # scan rows, columns
    sig_shape = [sy, sx]            # detector rows, columns
    [raw_csr]
    indptr_file = "rowptr.raw"      # ny*nx + 1 offsets (leading 0), or ny*nx per-frame END offsets ("short")
    indptr_dtype = "<i8"
    indices_file = "coords.raw"     # flat detector index py*sx + px of every count
    indices_dtype = "<u4"
    data_file = "values.raw"        # counts (any integer or float dtype)
    data_dtype = "<u2"

Frame f = y*nx + x holds the events ptr[f]:ptr[f+1]. Indices outside [0, sy*sx) are not checked at startup (that
would mean reading the whole file): sum_frames reports them as an error, the virtual-image kernels skip them.
Dtypes numba cannot use (non-native byte order, float16, bool) are converted block by block for virtual images.

The kernels are numba-parallel; numba's default (workqueue) threading layer aborts the process when parallel
kernels are launched from several threads at once, so all kernel calls of this module are serialised by a lock.
"""
from __future__ import annotations

import threading
import tomllib
from pathlib import Path

import numba
import numpy as np

_KERNEL_LOCK = threading.Lock()         # one parallel kernel at a time (see above)
_WARM = set()                           # kernel signatures compiled by warmup()


def _kernel_dtype(dt: np.dtype, what, src) -> np.dtype:
    """The dtype the kernels read `dt` as: native byte order, float16 -> float32, bool -> uint8."""
    if dt.kind == "b":
        return np.dtype(np.uint8)
    if dt.kind not in ("iu" if what == "indices" else "iuf"):
        raise ValueError(f"{src}: {what}_dtype {dt.str!r} is not supported "
                         f"({'integer' if what == 'indices' else 'integer or float'} types only)")
    if dt.kind == "f" and dt.itemsize < 4:
        return np.dtype(np.float32)
    return dt.newbyteorder("=")


def _memmap(path, dtype):
    if Path(path).stat().st_size == 0:         # np.memmap cannot map an empty file (scan without a single count)
        return np.zeros(0, dtype)
    return np.memmap(path, dtype=dtype, mode="r")


def _shape2(v, what, src):
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(n, int) and n > 0 for n in v)):
        raise ValueError(f"{src}: params.{what} must be two positive integers, got {v!r}")
    return int(v[0]), int(v[1])


class RawCSRReader:
    """One raw_csr acquisition; implements :class:`stemview.readers.Reader`."""

    sparse = True

    def __init__(self, descriptor):
        src = Path(descriptor)
        cfg = tomllib.loads(src.read_text())
        params, r = cfg.get("params", {}), dict(cfg.get("raw_csr", {}))
        if str(params.get("filetype", "raw_csr")).lower() != "raw_csr":
            raise ValueError(f"{src}: params.filetype is {params['filetype']!r}, expected 'raw_csr'")
        self.nav_shape = _shape2(params.get("nav_shape"), "nav_shape", src)
        self.sig_shape = _shape2(params.get("sig_shape"), "sig_shape", src)
        self.n_sig = self.sig_shape[0] * self.sig_shape[1]
        arrays = {}
        for kind in ("indptr", "indices", "data"):
            if f"{kind}_file" not in r or f"{kind}_dtype" not in r:
                raise ValueError(f"{src}: [raw_csr] needs {kind}_file and {kind}_dtype")
            path = Path(r[f"{kind}_file"])
            path = path if path.is_absolute() else src.parent / path
            arrays[kind] = (path, np.dtype(r[f"{kind}_dtype"]))
        self.files = [str(src)] + [str(p) for p, _ in arrays.values()]       # for cache fingerprints
        n = self.nav_shape[0] * self.nav_shape[1]
        ptr = np.asarray(_memmap(*arrays["indptr"])).astype(np.int64)
        if len(ptr) == n:                       # short row pointer holds per-frame END offsets
            ptr = np.concatenate([[0], ptr])
        self.ptr = ptr
        self.idx = _memmap(*arrays["indices"])
        self.val = _memmap(*arrays["data"])
        self._kidx = _kernel_dtype(self.idx.dtype, "indices", src)
        self._kval = _kernel_dtype(self.val.dtype, "data", src)
        self._convert = self._kidx != self.idx.dtype or self._kval != self.val.dtype
        self._src = src
        if len(ptr) != n + 1 or ptr[0] != 0 or ptr[-1] != len(self.val) or len(self.idx) != len(self.val) \
                or (np.diff(ptr) < 0).any():
            raise ValueError(f"{src}: inconsistent CSR data: nav_shape {self.nav_shape} needs {n} or {n + 1} row "
                             f"pointer entries (got {len(ptr)}, last {ptr[-1] if len(ptr) else None}), "
                             f"{len(self.idx)} indices, {len(self.val)} values")

    def __repr__(self):
        return f"RawCSRReader({self.files[0]!r}, nav {self.nav_shape}, sig {self.sig_shape})"

    def _clip(self, y0, y1, x0, x1):
        ny, nx = self.nav_shape
        return max(y0, 0), min(y1, ny), max(x0, 0), min(x1, nx)

    def sum_frames(self, y0, y1, x0, x1):
        a, b, c, d = self._clip(y0, y1, x0, x1)
        acc = np.zeros(self.n_sig, np.float64)
        if a >= b or c >= d:
            return acc, 0
        nx = self.nav_shape[1]
        for y in range(a, b):                   # one contiguous CSR span per scan row
            lo, hi = self.ptr[y * nx + c], self.ptr[y * nx + d]
            ix = np.asarray(self.idx[lo:hi]).astype(np.intp)
            try:
                cnt = np.bincount(ix, weights=np.asarray(self.val[lo:hi], np.float64), minlength=self.n_sig)
            except ValueError:                  # negative index
                cnt = None
            if cnt is None or len(cnt) != self.n_sig:
                raise ValueError(f"{self._src}: scan row {y} holds detector indices {ix.min()}..{ix.max()}, outside "
                                 f"the {self.sig_shape} detector (0..{self.n_sig - 1})")
            acc += cnt
        return acc, (b - a) * (d - c)

    def virtual_rows(self, weights, y0, y1, x0, x1, out):
        if weights.ndim != 2 or weights.shape[1] != self.n_sig:
            raise ValueError(f"weights must have shape (K, {self.n_sig}), got {weights.shape}")
        if out.shape != (weights.shape[0], y1 - y0, x1 - x0) or out.dtype != np.float32:
            raise ValueError(f"out must be float32 of shape {(weights.shape[0], y1 - y0, x1 - x0)}, "
                             f"got {out.dtype} {out.shape}")
        a, b, c, d = self._clip(y0, y1, x0, x1)
        if a >= b or c >= d:
            return
        nx = self.nav_shape[1]
        if self._convert:                       # only this block's events, in a dtype numba can read
            lo, hi = int(self.ptr[a * nx + c]), int(self.ptr[(b - 1) * nx + d])
            idx, val, base = self.idx[lo:hi].astype(self._kidx), self.val[lo:hi].astype(self._kval), lo
        else:
            idx, val, base = self.idx, self.val, 0
        args = (self.ptr, idx, val, base, self.n_sig, nx, a, b, c, d, y0, x0)
        with _KERNEL_LOCK:
            if weights.shape[0] == 1:                                       # scalar accumulator: ~4x faster
                _virtual_rows_1(*args, np.ascontiguousarray(weights[0], np.float32), out[0])
            else:                                                           # (n_sig, K): a pixel's K weights adjacent
                _virtual_rows_k(*args, np.ascontiguousarray(np.asarray(weights, np.float32).T), out)

    def warmup(self):
        """Compile the kernels for this reader's array types on a one-event in-memory scan (not the data)."""
        ro = (not self._convert and not self.idx.flags.writeable, not self._convert and not self.val.flags.writeable)
        sig = (self._kidx.str, self._kval.str, *ro)
        if sig in _WARM:
            return
        idx, val = np.zeros(1, self._kidx), np.ones(1, self._kval)
        idx.setflags(write=not ro[0]); val.setflags(write=not ro[1])     # read-only memmaps: another signature
        args = (np.array([0, 1], np.int64), idx, val, 0, 1, 1, 0, 1, 0, 1, 0, 0)
        with _KERNEL_LOCK:
            _virtual_rows_1(*args, np.zeros(1, np.float32), np.zeros((1, 1), np.float32))
            _virtual_rows_k(*args, np.zeros((1, 2), np.float32), np.zeros((2, 1, 1), np.float32))
        _WARM.add(sig)


@numba.njit(parallel=True, nogil=True, cache=True)
def _virtual_rows_1(ptr, idx, val, base, n_sig, ncols, a, b, c, d, y0, x0, w, out):
    """out[y - y0, x - x0] += sum_q w[idx[q]] * val[q] over the events q of frame (y, x), for y in [a, b),
    x in [c, d); idx / val hold the events from number `base` on. Per frame the sum is accumulated in float64
    (in event order) and added to out once. Events with an index outside [0, n_sig) are skipped."""
    for i in numba.prange(b - a):
        y = a + i
        for x in range(c, d):
            f = y * ncols + x
            acc = 0.0
            for q in range(ptr[f] - base, ptr[f + 1] - base):
                p = idx[q]
                if p < 0 or p >= n_sig:
                    continue
                acc += w[p] * val[q]
            out[y - y0, x - x0] += acc


@numba.njit(parallel=True, nogil=True, cache=True)
def _virtual_rows_k(ptr, idx, val, base, n_sig, ncols, a, b, c, d, y0, x0, wt, out):
    """K detectors at once, wt = weights.T (n_sig, K); same arithmetic per detector as _virtual_rows_1."""
    K = wt.shape[1]
    for i in numba.prange(b - a):
        y = a + i
        acc = np.empty(K, np.float64)
        for x in range(c, d):
            f = y * ncols + x
            acc[:] = 0.0
            for q in range(ptr[f] - base, ptr[f + 1] - base):
                p = idx[q]
                if p < 0 or p >= n_sig:
                    continue
                v = val[q]
                for k in range(K):
                    acc[k] += wt[p, k] * v
            for k in range(K):
                out[k, y - y0, x - x0] += acc[k]


def open_raw_csr(location: str, **options) -> RawCSRReader:
    """Entry point ``stemview.readers: raw_csr``; ``location`` is the descriptor TOML. No options."""
    if options:
        raise TypeError(f"raw_csr reader takes no options, got {', '.join(sorted(options))}")
    return RawCSRReader(location)
