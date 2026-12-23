"""Dense 4D-STEM data in HDF5 files: plain datasets, Berkeley EMD (legacy) and EMD 1.0 / py4DSTEM.

    reader = open_hdf5("scan.h5")                              # auto-discovery
    reader = open_hdf5("scan.h5:/entry/data/data")             # explicit dataset (also: dataset="/entry/...")
    reader = open_hdf5("scan.h5", axes="sy sx ny nx")          # on-disk axis order other than (ny, nx, sy, sx)
    reader = open_hdf5("stack.h5", scan=[256, 256])            # a 3D stack of frames, scanned row by row

Requires ``h5py`` (``pip install 'stemview[hdf5]'``).

Discovery (no internal path, or the path names a group): within the file (or that group)
1. EMD array groups: a group with attribute ``emd_group_type`` = 1 (Berkeley EMD as written by py4DSTEM <= 0.13,
   LiberTEM test data, ...) or ``"array"`` (EMD 1.0 as written by emdfile / py4DSTEM >= 0.14) whose ``data``
   dataset is 4D;
2. otherwise every 4D numeric dataset (e.g. HyperSpy ``.hspy``: ``/Experiments/<title>/data``).
3. in a file without 4D data, the 3D numeric dataset (frames, sy, sx): options ``scan``, ``skip_frames``, ``flyback``
   and the scan-shape rules of readers/formats.py.
Exactly one candidate must remain; otherwise the error lists them and says how to choose.

Axis order: default ``ny nx sy sx`` (scan rows, scan cols, detector rows, detector cols - what py4DSTEM, LiberTEM
and HyperSpy write). The ``axes`` option gives any permutation, e.g. ``"sy sx ny nx"`` (detector-major) or
``"nx ny sx sy"`` (a column-major writer such as MATLAB). Without the option, EMD dim names (``R_x``/``Rx`` vs
``Q_x``/``Qx``/``k_x``) decide whether the scan or the detector axes come first (their order within each pair is
kept, as in py4DSTEM where ``x`` is the first array axis).

Reading: a request rectangle is read in tiles that fit the memory budget ``chunk_mb`` (raw tile plus its float32
copy for virtual images) and, for chunked datasets, start and end on chunk boundaries along the scan axes, so every
chunk is decompressed once per pass. The dataset is opened with a chunk cache that holds a few chunks, which keeps
repeated single-frame reads (hover) from decompressing the same chunk again.

An uncompressed, unchunked dataset in the default axis order is not read through HDF5 at all: its bytes are mapped
(readers/frames.py), which is 10-60x faster and gives live previews. ``mmap = false`` turns that off.

Compression filters beyond gzip/lzf/szip (bitshuffle, LZ4, Blosc, ...) work if ``hdf5plugin`` is installed.

Threads: h5py serialises every HDF5 call behind one global lock, so reads (including gzip/lzf decompression) of
different readers never run in parallel. The reader additionally guards its dataset with its own lock; the
numpy work after a read (float64 sums, the float32 ``weights @ frames`` product in BLAS) runs outside both locks
and releases the GIL, so several threads overlap computation with each other's reads.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path

import numpy as np

try:
    import h5py
except ImportError as exc:      # the module must import without h5py so the entry point can report the extra
    h5py = None
    _H5PY_ERROR = exc
try:                            # optional: registers bitshuffle / LZ4 / Blosc / ... filters if installed
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

from .formats import scan_shape
from .frames import FrameReader, map_frames

__all__ = ["DEFAULT_CHUNK_MB", "HDF5Reader", "open_hdf5"]

DEFAULT_CHUNK_MB = 256
CANONICAL = ("ny", "nx", "sy", "sx")
_NAV, _SIG = ("ny", "nx"), ("sy", "sx")
_CACHE_SLOTS = 10007            # prime, as HDF5 recommends for the chunk-cache hash table
_MIN_CACHE = 1 << 20            # HDF5's default chunk cache (1 MiB)


def open_hdf5(location: str, *, dataset: str | None = None, axes=None, chunk_mb: float = DEFAULT_CHUNK_MB,
              swmr: bool = False, mmap: bool = True, scan=None, skip_frames: int = 0, flyback: int = 0) -> HDF5Reader:
    """Reader factory for the ``hdf5`` entry point.

    ``location``: ``path/to/file.h5`` or ``path/to/file.h5:/internal/path`` (a dataset, or a group to search in).
    Options (the config's ``[source]`` table): ``dataset`` (internal path, alternative to the suffix), ``axes``
    (on-disk axis order, e.g. ``"sy sx ny nx"`` or a list of the four names), ``chunk_mb`` (memory budget per read
    in MiB, default 256), ``swmr`` (open in SWMR read mode, for a file that a SWMR writer still appends to), ``mmap``
    (default true: map uncompressed data; false: always read through HDF5, e.g. on a spinning disk under Windows).
    For a 3D stack: ``scan`` ([ny, nx]), ``skip_frames`` (at the start), ``flyback`` (dropped after every scan row).
    """
    if h5py is None:
        raise ImportError("the hdf5 reader needs h5py: pip install 'stemview[hdf5]'") from _H5PY_ERROR
    path, internal = _split_location(location)
    if internal is not None and dataset is not None and _norm(internal) != _norm(dataset):
        raise ValueError(f"dataset given twice: {internal!r} in the location and dataset={dataset!r}")
    return HDF5Reader(path, dataset=internal if internal is not None else dataset, axes=axes,
                      chunk_mb=chunk_mb, swmr=swmr, mmap=mmap, scan=scan, skip_frames=skip_frames, flyback=flyback)


class HDF5Reader:
    """One dense 4D dataset in an HDF5 file; implements :class:`stemview.readers.Reader`.

    Attributes besides the protocol: ``path``, ``dataset`` (internal path), ``axes`` (on-disk axis order),
    ``dtype``, ``chunk_bytes`` (memory budget per read) and ``metadata`` (format, layout and whatever calibration
    the file carries; see :meth:`_collect_metadata`).
    """

    sparse = False
    can_step = False

    def __init__(self, path, *, dataset: str | None = None, axes=None, chunk_mb: float = DEFAULT_CHUNK_MB,
                 swmr: bool = False, mmap: bool = True, scan=None, skip_frames: int = 0, flyback: int = 0):
        if h5py is None:
            raise ImportError("the hdf5 reader needs h5py: pip install 'stemview[hdf5]'") from _H5PY_ERROR
        if not chunk_mb > 0:
            raise ValueError(f"chunk_mb must be > 0, got {chunk_mb!r}")
        self.path = Path(path)
        self.chunk_bytes = int(chunk_mb * (1 << 20))
        self._lock = threading.Lock()
        self._file = h5py.File(self.path, "r", swmr=bool(swmr))
        try:
            ds, emd_group = _resolve(self._file, dataset)
            if ds.dtype.kind not in "biuf":
                raise TypeError(f"{self.path}:{ds.name} has dtype {ds.dtype}; only real numeric data is supported")
            mmap = mmap and not swmr
            if ds.ndim == 3:
                if axes is not None:
                    raise ValueError(f"axes: {self.path}:{ds.name} is a stack (frames, sy, sx), its order is fixed")
                self._setup_stack(ds, mmap, scan, skip_frames, flyback)
            elif scan is not None or skip_frames or flyback:
                raise ValueError(f"scan, skip_frames and flyback are for 3D stacks; {self.path}:{ds.name} has shape "
                                 f"{ds.shape}")
            else:
                self._setup(ds, emd_group, axes)
                if mmap:
                    self._map()
        except BaseException:
            self._file.close()
            raise

    # ------------------------------------------------------------------ setup
    def _setup(self, ds, emd_group, axes):
        dims = _emd_dims(emd_group) if emd_group is not None else _hspy_dims(ds)
        if axes is not None:
            order, source = _parse_axes(axes), "option"
        else:
            order = _axes_from_names([d.get("name") for d in dims]) if dims else None
            order, source = (order, "dim names") if order else (CANONICAL, "default")
        self.dataset = ds.name
        self.axes = order
        self.dtype = ds.dtype
        self.nbytes = ds.size * ds.dtype.itemsize
        size = dict(zip(order, ds.shape))
        self.nav_shape = (int(size["ny"]), int(size["nx"]))
        self.sig_shape = (int(size["sy"]), int(size["sx"]))
        self.n_sig = self.sig_shape[0] * self.sig_shape[1]

        # chunk geometry along the scan axes; contiguous data: prefer whole scan rows
        if ds.chunks is not None:
            chunk = dict(zip(order, ds.chunks))
            self._nav_chunk = (int(chunk["ny"]), int(chunk["nx"]))
            chunk_nbytes = int(np.prod(ds.chunks)) * ds.dtype.itemsize
        else:
            self._nav_chunk = (1, max(1, self.nav_shape[1]))
            chunk_nbytes = 0
        cache = self._open(ds, chunk_nbytes)

        # how disk axes map onto (nav, sig)
        self._nav_axes = tuple(i for i, t in enumerate(order) if t in _NAV)     # disk positions, disk order
        self._sig_axes = tuple(i for i, t in enumerate(order) if t in _SIG)
        self._nav_swapped = order[self._nav_axes[0]] == "nx"                    # disk nav order is (nx, ny)
        self._sig_swapped = order[self._sig_axes[0]] == "sx"
        self._sig_disk_shape = tuple(ds.shape[i] for i in self._sig_axes)
        self.metadata = self._collect_metadata(ds, emd_group, dims, source, cache)

    def _open(self, ds, chunk_nbytes) -> int:
        """Reopen `ds` with a chunk cache that holds a few chunks (at least one, at most the budget); its size."""
        cache = max(_MIN_CACHE, min(4 * chunk_nbytes, self.chunk_bytes), chunk_nbytes)
        dapl = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
        dapl.set_chunk_cache(_CACHE_SLOTS, cache, 0.75)
        self._ds = h5py.Dataset(h5py.h5d.open(ds.file.id, ds.name.encode(), dapl))   # ds.file: external links
        return cache

    def _mapped(self) -> dict | None:
        """FrameReader arguments that map the data, if the frames lie in the file one after the other."""
        ds = self._ds
        offset = ds.id.get_offset()             # None: chunked, compact, external storage, virtual or never written
        if ds.chunks is not None or offset is None or \
                not h5py.h5t.py_create(ds.dtype, logical=True).equal(ds.id.get_type()):     # e.g. 12-bit integers
            return None
        n = int(np.prod(ds.shape[:-2]))         # ds.file: an external link leads to another file
        data = map_frames(ds.file.filename, ds.dtype, ds.shape[-2:], offset)
        return dict(data, count=n) if data["count"] >= n else None          # else a truncated file: HDF5 reports it

    def _use(self, r: FrameReader):
        """Let `r` answer the Reader methods."""
        self.sum_frames, self.virtual_rows, self.warmup = r.sum_frames, r.virtual_rows, r.warmup
        self.combine_frames = r.combine_frames
        self.can_step = self.metadata["mapped"] = r.can_step

    def _map(self):
        data = self._mapped() if self.axes == CANONICAL else None
        if data is not None:
            self._use(FrameReader(self.nav_shape, self.sig_shape, **data, block_bytes=self.chunk_bytes))

    def _setup_stack(self, ds, mmap, scan, skip, flyback):
        """A 3D dataset (frames, sy, sx): mapped if possible, else read through HDF5 in blocks of whole chunks."""
        cache = self._open(ds, int(np.prod(ds.chunks)) * ds.dtype.itemsize if ds.chunks else 0)
        self.dataset, self.axes, self.dtype = ds.name, ("frames", "sy", "sx"), ds.dtype
        self.sig_shape = (int(ds.shape[1]), int(ds.shape[2]))
        self.n_sig = self.sig_shape[0] * self.sig_shape[1]
        self.nav_shape, rule = scan_shape(ds.shape[0], scan, None, self.path.name, skip, flyback)
        self.nbytes = ds.size * ds.dtype.itemsize
        self.metadata = dict(self._collect_metadata(ds, None, [], "stack", cache), frames=int(ds.shape[0]), scan_from=rule)
        data = (self._mapped() if mmap else None) or dict(count=ds.shape[0], src=self._ds)
        self._use(FrameReader(self.nav_shape, self.sig_shape, **data, skip=skip, flyback=flyback,
                              block_bytes=self.chunk_bytes))

    def _collect_metadata(self, ds, emd_group, dims, axes_source, cache):
        """Format/layout facts plus cheaply available calibration.

        ``dims``: per canonical axis (``ny``, ``nx``, ``sy``, ``sx``) a dict with ``name``, ``units`` and, for
        numeric axis vectors, ``origin`` and ``step`` (from the first two entries) - from EMD ``dim`` datasets or
        HyperSpy ``axis-i`` groups. ``calibration``: the scalar entries of a py4DSTEM ``Calibration`` (e.g.
        ``Q_pixel_size``, ``Q_pixel_units``, ``R_pixel_size``, ``R_pixel_units``, ``QR_rotation_degrees``).
        ``calib``: what of these a dataset uses unless its config says otherwise (see `_file_calib`).
        """
        md = {
            "format": _format_of(emd_group, ds),
            "file": str(self.path),
            "dataset": ds.name,
            "shape": tuple(int(n) for n in ds.shape),
            "dtype": str(ds.dtype),
            "axes": " ".join(self.axes),
            "axes_source": axes_source,
            "chunks": None if ds.chunks is None else tuple(int(c) for c in ds.chunks),
            "compression": ds.compression,
            "chunk_cache_bytes": int(cache),
            "mapped": False,
        }
        if emd_group is not None:
            cls = _text(emd_group.attrs.get("python_class", emd_group.attrs.get("py4dstem_class")))
            if cls:
                md["python_class"] = cls
        if dims:
            md["dims"] = {self.axes[i]: d for i, d in enumerate(dims)}
        if emd_group is not None:
            cal = _py4dstem_calibration(emd_group)
            if cal:
                md["calibration"] = cal
        md["calib"] = _file_calib(md)
        return md

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        with self._lock:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return (f"HDF5Reader({str(self.path)!r}, dataset={self.dataset!r}, axes={' '.join(self.axes)!r}, "
                f"nav={self.nav_shape}, sig={self.sig_shape}, dtype={self.dtype})")

    # ------------------------------------------------------------------ Reader protocol
    def sum_frames(self, y0, y1, x0, x1):
        a, b, c, d = self._clip(y0, y1, x0, x1)
        if a >= b or c >= d:
            return np.zeros(self.n_sig, np.float64), 0
        acc = np.zeros(self._sig_disk_shape, np.float64)
        frame_bytes = self.n_sig * self.dtype.itemsize
        for ya, yb, xa, xb in self._tiles(a, b, c, d, frame_bytes):
            block = self._read(ya, yb, xa, xb)
            acc += block.sum(axis=self._nav_axes, dtype=np.float64)
        if self._sig_swapped:
            acc = acc.T
        return np.ascontiguousarray(acc).reshape(self.n_sig), (b - a) * (d - c)

    def combine_frames(self, pick, y0, x0, op="sum"):
        a, b, c, d = self._clip(y0, y0 + pick.shape[0], x0, x0 + pick.shape[1])
        out, n = np.zeros(self.n_sig), 0
        for ya, yb, xa, xb in self._tiles(a, b, c, d, self.n_sig * self.dtype.itemsize) if a < b and c < d else ():
            here = pick[ya - y0:yb - y0, xa - x0:xb - x0]
            if not here.any():
                continue
            ys, xs = np.flatnonzero(here.any(1)), np.flatnonzero(here.any(0))           # read no more than their box
            (a, b), (c, d) = (ys[0], ys[-1] + 1), (xs[0], xs[-1] + 1)
            order = tuple(self.axes.index(t) for t in CANONICAL)
            f = self._read(ya + a, ya + b, xa + c, xa + d).transpose(order)[here[a:b, c:d]].reshape(-1, self.n_sig)
            v = f.sum(0, dtype=np.float64) if op == "sum" else np.fmax.reduce(f, 0).astype(np.float64)
            out, n = (v if not n else out + v if op == "sum" else np.fmax(out, v)), n + len(f)
        return out, n

    def virtual_rows(self, weights, y0, y1, x0, x1, out):
        a, b, c, d = self._clip(y0, y1, x0, x1)
        if a >= b or c >= d:
            return
        w = np.ascontiguousarray(weights, np.float32)
        k = w.shape[0]
        if w.shape != (k, self.n_sig):
            raise ValueError(f"weights shape {weights.shape}, expected (K, {self.n_sig})")
        if self._sig_swapped:      # bring the weights into the on-disk detector order once, not every frame
            sy, sx = self.sig_shape
            w = np.ascontiguousarray(w.reshape(k, sy, sx).transpose(0, 2, 1)).reshape(k, self.n_sig)
        frame_bytes = self.n_sig * (self.dtype.itemsize + (0 if self.dtype == np.float32 else 4))
        sig_last = self._sig_axes == (2, 3)
        sig_first = self._sig_axes == (0, 1)
        for ya, yb, xa, xb in self._tiles(a, b, c, d, frame_bytes):
            block = self._read(ya, yb, xa, xb)
            m = (yb - ya) * (xb - xa)
            if sig_last:            # (nav, nav, sig, sig): frames are rows
                f = block.reshape(m, self.n_sig).astype(np.float32, copy=False).T
            elif sig_first:         # (sig, sig, nav, nav): frames are columns
                f = block.reshape(self.n_sig, m).astype(np.float32, copy=False)
            else:                   # interleaved: one transposing copy to (nav, nav, sig, sig)
                f = np.ascontiguousarray(block.transpose(self._nav_axes + self._sig_axes), dtype=np.float32)
                f = f.reshape(m, self.n_sig).T
            res = w @ f
            for i in np.flatnonzero(np.isnan(res).any(1)):          # NaN pixels without weight do not count
                res[i] = w[i, w[i] != 0] @ f[w[i] != 0]
            if self._nav_swapped:
                res = res.reshape(k, xb - xa, yb - ya).transpose(0, 2, 1)
            else:
                res = res.reshape(k, yb - ya, xb - xa)
            out[:, ya - y0:yb - y0, xa - x0:xb - x0] += res

    # ------------------------------------------------------------------ internals
    def _clip(self, y0, y1, x0, x1):
        ny, nx = self.nav_shape
        return max(int(y0), 0), min(int(y1), ny), max(int(x0), 0), min(int(x1), nx)

    def _read(self, ya, yb, xa, xb) -> np.ndarray:
        """The scan block [ya, yb) x [xa, xb) as stored (on-disk axis order)."""
        sel = tuple(slice(ya, yb) if t == "ny" else slice(xa, xb) if t == "nx" else slice(None)
                    for t in self.axes)
        with self._lock:
            return self._ds[sel]

    def _tiles(self, a, b, c, d, frame_bytes):
        """Split [a, b) x [c, d) into tiles of at most ``chunk_bytes`` (>= 1 frame), aligned to chunks.

        Tiles never cut a chunk that a larger tile could cover whole: full-width bands of whole chunk rows if
        they fit; else chunk rows split into whole-chunk column groups; else (one chunk exceeds the budget)
        sub-chunk tiles that never straddle a chunk boundary (the chunk cache serves the rest of the chunk).
        """
        m = max(1, self.chunk_bytes // frame_bytes)       # frames per tile
        cy, cx = self._nav_chunk
        w = d - c
        if w * cy <= m:                                   # full-width bands of whole chunk rows
            rows, cols = _cuts(a, b, (m // w) // cy * cy, cy), [(c, d)]
        elif cy * cx <= m:                                # one chunk row, whole-chunk column groups
            rows, cols = _cuts(a, b, cy, cy), _cuts(c, d, (m // cy) // cx * cx, cx)
        else:                                             # a chunk exceeds the budget: sub-chunk tiles
            tw = min(cx, m)
            rows, cols = _cuts(a, b, max(1, min(cy, m // tw)), cy), _cuts(c, d, tw, cx)
        for ya, yb in rows:
            for xa, xb in cols:
                yield ya, yb, xa, xb


def _cuts(lo, hi, step, chunk):
    """Intervals covering [lo, hi): ``step`` long, cut at multiples of ``chunk`` (step is a multiple of chunk,
    or smaller than it - then an interval never crosses a chunk boundary)."""
    out = []
    p = lo
    while p < hi:
        if step >= chunk:
            q = (p // chunk) * chunk + step
        else:
            q = min(p + step, (p // chunk + 1) * chunk)
        q = min(q, hi)
        out.append((p, q))
        p = q
    return out


# ---------------------------------------------------------------------- location / discovery
def _split_location(location) -> tuple[Path, str | None]:
    """``file.h5`` or ``file.h5:/internal/path``; the file part is the shortest prefix that is an existing file
    (so Windows drive letters and ``:`` inside the internal path both work)."""
    s = str(location)
    if Path(s).is_file():
        return Path(s), None
    for i, ch in enumerate(s):
        if ch == ":" and Path(s[:i]).is_file():
            return Path(s[:i]), s[i + 1:] or None
    raise FileNotFoundError(f"no such file: {s!r} (expected 'file.h5' or 'file.h5:/internal/path')")


def _norm(p: str) -> str:
    return "/" + p.strip("/")


def _resolve(f, internal):
    """(dataset, emd_group or None) for the internal path (a dataset or a group to search) or the whole file."""
    if internal is None:
        return _discover(f, f.filename)
    obj = f.get(_norm(internal))
    if obj is None:
        raise KeyError(f"{internal!r} not found in {f.filename}{_listing(_scan(f)[2], ' (4D datasets: ', ')')}")
    if isinstance(obj, h5py.Group):
        return _discover(obj, f"{f.filename}:{obj.name}")
    if not isinstance(obj, h5py.Dataset):
        raise TypeError(f"{f.filename}:{obj.name} is neither a dataset nor a group")
    if obj.ndim == 3:
        return obj, None
    if obj.ndim != 4:
        raise ValueError(f"{f.filename}:{obj.name} has shape {obj.shape}; a 4D (scan, scan, detector, detector) or 3D "
                         "(frames, detector, detector) dataset is required")
    parent = obj.parent
    emd = parent if obj.name.rsplit("/", 1)[-1] == "data" and _emd_type(parent) is not None else None
    return obj, emd


def _scan(group):
    """Walk ``group``: (EMD array groups with 4D data, other 4D datasets, all 4D datasets, >=3D datasets)."""
    emd, plain, nd3 = [], [], []

    def visit(_name, obj):
        if isinstance(obj, h5py.Group):
            if _emd_type(obj) is not None:
                data = obj.get("data")
                if isinstance(data, h5py.Dataset) and data.ndim == 4 and data.dtype.kind in "biuf":
                    emd.append(obj)
        elif isinstance(obj, h5py.Dataset) and obj.ndim >= 3 and obj.dtype.kind in "biuf":
            (plain if obj.ndim == 4 else nd3).append(obj)

    visit(group.name, group)            # the group itself may be the EMD array (location names it)
    group.visititems(visit)
    emd_data = {g["data"].name for g in emd}
    others = [d for d in plain if d.name not in emd_data]
    return emd, others, [g["data"] for g in emd] + others, nd3


def _discover(group, where):
    emd, plain, _, nd3 = _scan(group)
    if len(emd) == 1:
        return emd[0]["data"], emd[0]
    if len(emd) > 1:
        raise LookupError(
            f"{where} holds {len(emd)} EMD 4D arrays; choose one with 'file.h5:/path' or the 'dataset' option:"
            + _listing([g["data"] for g in emd], "\n", ""))
    if len(plain) == 1:
        return plain[0], None
    if len(plain) > 1:
        raise LookupError(
            f"{where} holds {len(plain)} 4D datasets; choose one with 'file.h5:/path' or the 'dataset' option:"
            + _listing(plain, "\n", ""))
    stacks = [d for d in nd3 if d.ndim == 3]
    if len(stacks) == 1:
        return stacks[0], None
    hint = _listing(nd3, " Datasets with >= 3 dims (name a 3D frame stack with 'file.h5:/path'):\n", "") if nd3 else ""
    raise LookupError(f"no 4D dataset found in {where}.{hint}")


def _listing(datasets, head, tail):
    if not datasets:
        return ""
    return head + "\n".join(f"  {d.name}  shape={tuple(d.shape)} dtype={d.dtype}" for d in datasets) + tail


# ---------------------------------------------------------------------- axes
def _parse_axes(axes) -> tuple[str, ...]:
    toks = axes.replace(",", " ").split() if isinstance(axes, str) else [str(t) for t in axes]
    toks = tuple(t.strip().lower() for t in toks)
    if sorted(toks) != sorted(CANONICAL):
        raise ValueError(f"axes must name each of {' '.join(CANONICAL)} once (on-disk order), got {axes!r}")
    return toks


def _axes_from_names(names):
    """On-disk axis order from EMD-style dim names (R_x/Rx = scan, Q_x/Qx/k_x = detector), or None."""
    kinds = []
    for n in names:
        s = (_text(n) or "").lower().replace("_", "").replace(" ", "")
        if s in ("rx", "ry"):
            kinds.append("n")
        elif s in ("qx", "qy", "kx", "ky"):
            kinds.append("s")
        else:
            return None
    if len(kinds) != 4 or kinds.count("n") != 2:
        return None
    it = {"n": iter(_NAV), "s": iter(_SIG)}
    return tuple(next(it[k]) for k in kinds)


# ---------------------------------------------------------------------- metadata helpers
def _text(v):
    if v is None:
        return None
    if isinstance(v, bytes | np.bytes_):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray) and v.shape == ():
        return _text(v[()])
    return str(v)


def _emd_type(group):
    """'array' for an EMD array group (emd_group_type 1 or 'array'), else None."""
    t = group.attrs.get("emd_group_type")
    if t is None:
        return None
    if isinstance(t, bytes | np.bytes_ | str):
        return "array" if _text(t) == "array" else None
    try:
        return "array" if int(t) == 1 else None
    except (TypeError, ValueError):
        return None


def _format_of(emd_group, ds):
    if emd_group is None:
        return "hspy" if _hspy_group(ds) is not None else "hdf5"
    t = emd_group.attrs.get("emd_group_type")
    if isinstance(t, bytes | np.bytes_ | str):
        return "emd-1.0"                       # emdfile: py4DSTEM >= 0.14
    return "py4dstem-0.13" if "dim0" in emd_group else "emd-legacy"


def _scalar(ds):
    """Python value of a scalar dataset, or None if it is not a small scalar."""
    if not isinstance(ds, h5py.Dataset) or ds.shape != ():
        return None
    v = ds[()]
    if isinstance(v, bytes | np.bytes_ | str):
        v = _text(v)
        return None if v == "_None" else v      # emdfile stores None as the string "_None"
    if isinstance(v, np.generic) and v.dtype.kind in "biuf":
        return v.item()
    return None


def _axis_entry(name, units, vec):
    d = {"name": _text(name) or "", "units": _text(units) or ""}
    if vec is not None and vec.dtype.kind in "iuf" and vec.ndim == 1 and len(vec) >= 1:
        d["origin"] = float(vec[0])
        if len(vec) >= 2:
            d["step"] = float(vec[1] - vec[0])
    return d


def _emd_dims(group):
    """Per on-disk axis: name/units/origin/step from EMD ``dim1..dim4`` (legacy) or ``dim0..dim3`` (0.13 / 1.0)."""
    base = 0 if "dim0" in group else 1
    dims = []
    for i in range(4):
        dset = group.get(f"dim{i + base}")
        if not isinstance(dset, h5py.Dataset):
            return []
        vec = dset[()] if dset.ndim == 1 and dset.shape[0] <= 1 << 16 else None
        dims.append(_axis_entry(dset.attrs.get("name"), dset.attrs.get("units"), vec))
    return dims


def _hspy_group(ds):
    g = ds.parent
    if ds.name.rsplit("/", 1)[-1] == "data" and all(f"axis-{i}" in g for i in range(4)):
        return g
    return None


def _hspy_dims(ds):
    """HyperSpy ``.hspy``: ``axis-i`` groups next to ``data`` with scale/offset/units/name attributes."""
    g = _hspy_group(ds)
    if g is None:
        return []
    dims = []
    for i in range(4):
        a = g[f"axis-{i}"].attrs
        d = {"name": _text(a.get("name")) or "", "units": _text(a.get("units")) or ""}
        if "offset" in a:
            d["origin"] = float(a["offset"])
        if "scale" in a:
            d["step"] = float(a["scale"])
        dims.append(d)
    return dims


def _py4dstem_calibration(group):
    """Scalar entries of a py4DSTEM Calibration found in the metadata bundles of ``group`` or its ancestors
    (``metadatabundle`` in EMD 1.0 / py4DSTEM >= 0.14, ``_metadata`` in py4DSTEM 0.13)."""
    g = group
    while True:
        for bundle in ("metadatabundle", "_metadata"):
            b = g.get(bundle)
            if not isinstance(b, h5py.Group):
                continue
            for name, md in b.items():
                cls = _text(md.attrs.get("python_class", md.attrs.get("py4dstem_class")))
                if isinstance(md, h5py.Group) and (name == "calibration" or cls == "Calibration"):
                    cal = {k: v for k, v in ((k, _scalar(x)) for k, x in md.items())
                           if v is not None and not k.startswith("_")}     # e.g. py4DSTEM's _root_treepath
                    if cal:
                        return cal
        if g.name == "/":
            return {}
        g = g.parent


_NM = {"nm": 1.0, "a": 0.1, "å": 0.1, "angstrom": 0.1, "ang": 0.1, "pm": 1e-3, "um": 1e3, "µm": 1e3, "μm": 1e3}
_K = {"mrad": ("mrad", 1.0), "rad": ("mrad", 1e3)}
_K |= {f.format(u): ("1/nm", 1 / nm) for u, nm in _NM.items() for f in ("1/{}", "{}^-1", "{}-1", "{}⁻¹")}


def _file_calib(md) -> dict:
    """Pixel sizes as a dataset config writes them: ``k_per_px`` + ``k_unit``, ``scan_step`` + ``scan_unit`` (nm).
    From the py4DSTEM Calibration, else from the axes (if both axes of a pair agree); unknown units are left out."""
    def pair(a, b):
        d = [md.get("dims", {}).get(t, {}) for t in (a, b)]
        steps = [abs(x.get("step", 0)) for x in d]
        ok = steps[0] > 0 and abs(steps[0] - steps[1]) <= 0.01 * steps[0] and d[0]["units"] == d[1]["units"]
        return (steps[0], d[0]["units"]) if ok else (None, "")

    def size(name, a, b):
        cal = md.get("calibration", {})
        v, u = cal.get(f"{name}_pixel_size"), cal.get(f"{name}_pixel_units")
        v, u = (v, u) if isinstance(v, (int, float)) and isinstance(u, str) and _norm_unit(u) in (_NM | _K) else pair(a, b)
        return v, _norm_unit(u)
    out = {}
    v, u = size("Q", "sy", "sx")
    if v and u in _K:
        out.update(k_per_px=float(v * _K[u][1]), k_unit=_K[u][0])
    v, u = size("R", "ny", "nx")
    if v and u in _NM:
        out.update(scan_step=float(v * _NM[u]), scan_unit="nm")
    return out


def _norm_unit(u: str) -> str:
    return re.sub(r"[\s${}\[\]()]", "", u).lower()
