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
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numba
import numpy as np

from ..core.kernels import KERNEL_LOCK, csr_combine, csr_virtual_1, csr_virtual_k, scan_frames

_WARM = set()                           # kernel signatures compiled by warmup()
CONVERT = 1 << 24                       # events converted at once for combine_frames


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
        self.nbytes = self.idx.nbytes + self.val.nbytes
        self._kidx = _kernel_dtype(self.idx.dtype, "indices", src)
        self._kval = _kernel_dtype(self.val.dtype, "data", src)
        self._convert = self._kidx != self.idx.dtype or self._kval != self.val.dtype
        self.can_step = not self._convert       # converting reads every event, however coarse the preview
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

    def combine_frames(self, pick, y0, x0, op="sum"):
        frames = scan_frames(self.nav_shape, y0, y0 + pick.shape[0], x0, x0 + pick.shape[1])[pick]
        frames = frames[frames >= 0]
        total, a, ends = np.zeros(self.n_sig), 0, self.ptr[frames + 1]
        while a < len(frames):                  # data to convert: at most CONVERT events at a time
            b = max(a + 1, int(np.searchsorted(ends, self.ptr[frames[a]] + CONVERT, "right"))) if self._convert else len(frames)
            part = frames[a:b]
            idx, val, base = self._events(part)
            events = int((ends[a:b] - self.ptr[part]).sum())        # few of them: no detector image per thread
            acc = np.zeros((int(np.clip(events // self.n_sig, 1, min(numba.get_num_threads(), len(part)))), self.n_sig))
            with KERNEL_LOCK:
                outside = csr_combine(self.ptr, idx, val, base, self.n_sig, part, op == "max", acc)
            if outside:
                raise ValueError(f"{self._src}: {outside} events of the selected frames lie outside the {self.sig_shape} detector")
            total = total + acc.sum(0) if op == "sum" else np.maximum(total, acc.max(0))
            a = b
        return total, len(frames)

    def _events(self, frames):
        """(indices, values, number of the first event) that the kernels need for these frames."""
        if not self._convert:
            return self.idx, self.val, 0
        base, hi = int(self.ptr[frames.min()]), int(self.ptr[frames.max() + 1])     # only these, in a dtype numba can read
        return self.idx[base:hi].astype(self._kidx), self.val[base:hi].astype(self._kval), base

    def virtual_rows(self, weights, y0, y1, x0, x1, out, step=1):
        if weights.ndim != 2 or weights.shape[1] != self.n_sig:
            raise ValueError(f"weights must have shape (K, {self.n_sig}), got {weights.shape}")
        rows = scan_frames(self.nav_shape, y0, y1, x0, x1, step)
        if out.shape != (len(weights), *rows.shape) or out.dtype != np.float32:
            raise ValueError(f"out must be float32 of shape {(len(weights), *rows.shape)}, got {out.dtype} {out.shape}")
        frames = rows.ravel()
        if not (frames >= 0).any():
            return
        idx, val, base = self._events(frames[frames >= 0])
        res = np.empty((len(weights), len(frames)), np.float32)
        self._kernel(self.ptr, idx, val, base, self.n_sig, frames, np.asarray(weights, np.float32), res)
        out += res.reshape(out.shape)

    @staticmethod
    def _kernel(ptr, idx, val, base, n_sig, frames, w, out):
        with KERNEL_LOCK:
            if len(w) == 1:
                csr_virtual_1(ptr, idx, val, base, n_sig, frames, np.ascontiguousarray(w[0]), out[0])
            else:
                csr_virtual_k(ptr, idx, val, base, n_sig, frames, np.ascontiguousarray(w.T), out)

    def warmup(self):
        """Compile the kernels for this reader's array types on a one-event in-memory scan (not the data)."""
        ro = (not self._convert and not self.idx.flags.writeable, not self._convert and not self.val.flags.writeable)
        sig = (self._kidx.str, self._kval.str, *ro)
        if sig in _WARM:
            return
        idx, val = np.zeros(1, self._kidx), np.ones(1, self._kval)
        idx.setflags(write=not ro[0]); val.setflags(write=not ro[1])     # read-only memmaps: another signature
        for k in (1, 2):
            self._kernel(np.array([0, 1], np.int64), idx, val, 0, 1, np.zeros(1, np.int64), np.zeros((k, 1), np.float32),
                         np.zeros((k, 1), np.float32))
        _WARM.add(sig)


def open_raw_csr(location: str, **options) -> RawCSRReader:
    """Entry point ``stemview.readers: raw_csr``; ``location`` is the descriptor TOML. No options."""
    if options:
        raise TypeError(f"raw_csr reader takes no options, got {', '.join(sorted(options))}")
    return RawCSRReader(location)
